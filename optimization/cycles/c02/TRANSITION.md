# C02 FP32 transition candidate

Prepared 2026-12-16. `transition_candidate.cuh` replaces only the pair transition's
FP32 widening projection and SwiGLU with one CUDA kernel. It leaves the pinned
LayerNorm and output projection/residual unchanged. No C01 or upstream source is
modified, and no performance improvement is asserted before the controlled test.

## Adapter interface

Include the header after the existing `trunk.cuh` include. The header also
includes `pairtrack.cuh`, which is protected by its upstream `#pragma once`.

```cpp
#include "transition_candidate.cuh"

// Existing baseline, chosen by the adapter when the intervention is off:
transition<float>(pair, (size_t)n * n, 128, 4, blockPrefix + ".pairTransition");

// Candidate, chosen by the adapter when the intervention is on:
c02transition::run(pair, (size_t)n * n, blockPrefix + ".pairTransition", true);
```

`c02transition::run(..., false)` is also available and dispatches the unchanged
upstream `transition<float>()`. The adapter may retain its original baseline
call verbatim. The selected operation uses the native `STREAM` and cuBLAS handle.
All arrays are contiguous FP32 CUDA buffers on the initialized device.
`PAIR16` and `F32_TF32` must both be false; unsupported modes throw
`std::invalid_argument` before dispatch. The existing C ABI exception handler can
report that error. The candidate also checks the four expected parameter lengths.

For isolated widening equivalence or timing:

```cpp
c02transition::launch_up_swiglu(normalized, w1, gated, rows);
```

Inputs are `normalized[rows,128]` and `w1[128,1024]`; output is
`gated[rows,512]`. These pointers must not alias. `rows=0` performs no work;
positive counts must fit `INT_MAX`. This launcher allocates nothing and performs
no host/device synchronization. It does not add a last-error query; the adapter's
existing CUDA error handling and eventual synchronization remain responsible for
launch and asynchronous errors.

## Exact parameter interpretation

The pinned mapper forms `transition1` as
`cat([linear_no_bias_a.weight, linear_no_bias_b.weight], dim=0).T.contiguous()`.
The native row-major matrix is therefore `[128,1024]`, with the first 512 output
columns belonging to `a` and the next 512 to `b`. For row `r`, hidden channel `j`:

```text
a[r,j] = sum(k=0..127) normalized[r,k] * w1[k,     j]
b[r,j] = sum(k=0..127) normalized[r,k] * w1[k,512+j]
gated[r,j] = a[r,j] * sigm(a[r,j]) * b[r,j]
pair += gated @ transition2
```

`transition2` remains the mapper's `[512,128]` matrix. The candidate uses the
same FP32 `sigm()` helper and multiplication order as the original `swigluK`:
`1.f / (1.f + __expf(-a))`, then `a * sigmoid * b`. It introduces no alternate
sigmoid approximation, parameter conversion, transpose, repacking or rounding to
FP16/BF16/TF32. Scalar `__fmaf_rn` accumulates both projections in FP32 in increasing
input-channel order. cuBLAS may accumulate in another order, so FP32 equivalence
must be measured; bitwise agreement is not assumed.

The original LayerNorm is called through `lnPairRows<float>()`. The original
output GEMM is called through `linearIntoPairRows<float>()`, including its
`beta=1` residual into `into(pair)`. The residual and normalization conventions
therefore remain those of the baseline.

## Kernel and memory behavior

One CTA has 256 threads and covers 64 rows by 64 hidden channels. Each thread owns
four rows and four hidden channels, holding 16 `a` and 16 `b` FP32 accumulators.
The reduction walks eight 16-channel tiles. Cooperative loads stage normalized
inputs and both weight halves in 12,544 bytes of static shared memory. All threads
reach both barriers, including on a partial final row tile; invalid input rows
are zero-filled and their outputs are not written. The final epilogue writes only
the `[rows,512]` gated result. There is no global `[rows,1024]` tensor.

The host wrapper reuses the baseline's `tr.x` and `tr.gated` scratch names and
caps a chunk at 65,536 rows. At the C02 128- and 256-token shapes, chunk boundaries
match the baseline exactly. At larger row counts, the baseline can choose a
whole-tensor memory policy while this candidate remains chunked; such shapes
need a separate comparison. The candidate allocates these two scratch buffers
lazily, so warm each shape and block before graph capture or measurement.
Baseline warming in the same process may retain its unused `tr.wide` buffer;
the intervention targets memory traffic, not a guaranteed reduction in that
process's recorded peak allocation.

At `N=256`, the avoided widening is 256 MiB per block. Eliminating its write and
subsequent read avoids 1 GiB of logical intermediate traffic for the two-block
execution test. That is an address-volume calculation, not measured DRAM traffic
or a speedup prediction. The C01 profiled widening plus SwiGLU cost was 14.328 ms
across two blocks, 10.33% of that profiled native eager pass. The baseline uses
cuBLAS; a custom FP32 GEMM can lose more arithmetic throughput than fusion saves.

## Pinned integration and validation boundary

- colabfold-cuda: `65305ff4581d8ce48e159741ff84da24a31ff04d`
- cpp submodule: `91cd02173fc13bca227ce3a5d749396fd86a508b`
- Nucleo: `030a0045a32b4961a38cdaddc690b4726255287a`
- Original mapper SHA256:
  `106d83521db5d1d4f2f4c44f9e9b1c52ed89d85f6cd56f1e85cc063004a177e0`

Integration uses the same Dell compiler, CUDA architecture and matched build
options as C01, with the C02 directory added to the include search path. No new
kernel library or environment dependency is needed. Do not add `--use_fast_math`
or enable TF32 for this strict-FP32 panel.

The main runner owns compilation and serialized GPU testing. The intended
comparison keeps input activations, original trained weights, all other stages,
precision and execution mode fixed. Check isolated gated outputs and complete
block/stack outputs against the baseline, including changed inputs and a partial
tile case; measure warmed interleaved timing and resident memory controls. Record
a slowdown or a numerical failure as a candidate result. Repeated trained-block
execution remains distinct from a validation of 48 actual checkpoint blocks.
