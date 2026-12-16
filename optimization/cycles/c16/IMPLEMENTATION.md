# C16 prototype handoff

Implements the separate C128 BF16 triangle described in the frozen
[design](DESIGN.md). Source-only status: no CUDA compilation, kernel execution,
parity result or speed claim. Root controls the first build and runtime audit.
The immutable C01 + C05 prefix and all original `native_stack_*` symbols remain
available in the same DSO. Only the new `native_stack_triangle_bf16_*` calls
execute C16; `native_stack_set_candidate` still accepts zero only.

## Build

From the study directory on Dell, after root releases the CPU/GPU benchmark slot:

```sh
CUDA_VISIBLE_DEVICES='' CUDA_HOME=/usr/local/cuda-12.9 CXX="$PWD/cycles/c01/toolchain/bin/g++" cycles/c03/.venv/bin/python -B cycles/c16/build.py
```

The recipe uses the existing C05 toolchain/architecture/optimization flags,
compiles the preserved baseline plus the new headers, links the same CUDA
libraries, and enforces an empty visible-device environment. No Torch import,
CUDA runtime initialization or environment installation is performed by the
build script. The subprocess deadline is 600 seconds. It writes a new
`build_receipts/<timestamp>/` with copied original headers, exact inputs, log,
command, hashes and binary; the first successful build publishes
`stack_stage.so` and `build.json`. Existing successful outputs are never
replaced. Failed receipts remain available for diagnosis.

`--verify-only` checks hashes without staging or compilation. `--native-source`
and `--cpp-source` allow an alternate local archive; the exact same tree digests
are mandatory. No source or checkpoint modification is accepted through them.

## Calls and retained data

Initialize once with the unchanged `native_stack_init(..., stream=1)`. Then:

```c
native_stack_triangle_bf16_prepare(257, 4096, (void*)1);
native_stack_triangle_bf16_run(z_bf16, mask_fp32, n, block, incoming, (void*)1);
```

`incoming=0` is outgoing and `incoming=1` incoming. Supported N is 101..257;
C128, contiguous CUDA BF16 pair input and FP32 mask are fixed contracts. The
routine updates the caller's pair in place and never reads or changes single.
All kernels and the private cuBLAS handle use explicit legacy stream 1. The
run function rejects a different initialized stream/device, insufficient
capacity, released scratch or active native VMM paging.

Preparation allocates eight private named scratch buffers, binds all loaded
blocks' BF16 matrices using `Wbf`, retains original FP32 affine pointers, and
synchronizes the preparation stream. Each original FP32 matrix has its own real
BF16 mirror; no FP16 storage is reinterpreted. Native pool generation deltas
around each `Wbf` call expose whether a mirror was newly allocated or reused.
The new routine does not alter the baseline global BLAS handle or precision
flags. A native weight-forget callback invalidates its retained operands.

Preparation is not algorithm warmup: call every actual shape/block/direction
before timing. No Wbf lookup, allocation, handle reconfiguration, synchronization
or cleanup occurs in the successful run path. Retain the DSO for all queued
work. Reprepare only after stream completion, outside timing/capture; discard
any graph before preparation or scratch/weight changes. Capture support is
unverified and outside this prototype's first tests.

`native_stack_triangle_bf16_stats(uint64_t* out, size_t count)` requires 16 host
slots, returns status, and performs no CUDA work. Slots are:

| Index | Meaning |
| --- | --- |
| 0..4 | schema=1, resource readiness, maximum N, chunk rows, loaded block count |
| 5..9 | successful preparations, current BF16 matrix bindings, logical BF16 matrix bytes, cumulative new mirror allocations, cumulative Wbf memory-generation delta |
| 10..12 | requested C16 scratch bytes, successful run enqueues, distinct (N, block, direction) enqueues since preparation |
| 13..15 | weight invalidations, scratch-release counter at preparation, retained-pointer fingerprint |

For 48 blocks expect 384 BF16 bindings and 18,874,368 logical matrix bytes.
At max_n=257/chunk4096, requested C16 scratch is 81,265,664 bytes; this capacity
is retained even for N128. These counts exclude allocator granularity and
internal cuBLAS allocations. Enqueue counters do not prove completed GPU work;
use the caller's synchronization and existing native/Torch/driver audits.
`unique_shape_runs` should stop changing after complete warmup. Read existing
native scratch/generation/release/VMM counters alongside these fields.

## Read-only operand audit

`native_stack_triangle_bf16_operands(block, incoming, uint64_t* out, 32)` returns
eight records `[CUDA address, rows, columns, dtype]` into host memory, with no
allocation, synchronization or copy. Dtype code 1 is BF16 and 2 FP32.

| Record | Name | Shape/type |
| --- | --- | --- |
| 0 | projection | [128,256] BF16 |
| 1 | gate | [128,256] BF16 |
| 2 | output_projection | [128,128] BF16 |
| 3 | output_gate | [128,128] BF16 |
| 4..7 | input scale, input bias, output scale, output bias | [1,128] FP32 |

The first two retain the C01 exporter's interleaved columns. Outgoing even/odd
columns correspond to original A/B; incoming even/odd correspond to original
B/A. Compare their transposed, deinterleaved values with the actual original
CUDA BF16 casts before timing. Compare output matrices against original
transposed BF16 casts, and affine arrays against original FP32 values bitwise.
The gated-store kernel undoes the incoming swap; cuBLAS then computes original
outgoing A Bᵀ or incoming Aᵀ B. Exported addresses are read-only and valid only
while the prepared model owns them. The harness owns any copy-out buffers and
must perform their allocation/copy/synchronization outside measured work.

## Numerical scope and review

Projection operands are BF16; their outputs stay FP32 through exp-based sigmoid,
projection multiplication and input mask, followed by one BF16 store. The
contraction stores BF16. Both normalizations use centered variance, FP32 affine
weights and BF16 output. Output gating rounds the complete update to BF16 before
adding the BF16 residual. No final gate factor is prematurely rounded.

The separate handle uses `CUBLAS_COMPUTE_32F`,
`CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION`, atomics disabled, host
alpha=1/beta=0 and a 4 MiB user workspace. The original Torch contraction's
BF16-reduction setting must be logged unchanged. CUDA/Triton reduction ordering,
FMA and sigmoid lowering, plus GEMM algorithm choice, remain explicit differences
to test. A source-shaped formula is not a bitwise guarantee; do not alter the
original arm or relax strict stage limits to accommodate a candidate failure.

Record `CUEQ_TRIMUL_FALLBACK_THRESHOLD` and `NUCLEO_FORCE_TORCH_TRIMUL_N`
so every reference stage actually uses the intended optimized CuEq branch.
Run original-input outgoing/incoming stage checks before cumulative prefixes or
any full stack. Preserve all [design gates](DESIGN.md), changed/reset controls,
masks, N257 tails, operand equality, baseline replay and residency checks. C15
results choose the later stack composition. No C08 cache, C09 graph, C10 adapter,
C13 weight-storage conversion or other candidate is included in this DSO.

Local checks passed: Python Ruff lint/format and mypy; all baseline/design hashes,
30 native files and 87 cpp headers matched. Independent source review checked
arithmetic boundaries, incoming/outgoing orientation, scratch lifetimes and ABI.
These checks do not substitute for a CUDA build or stage/runtime validation.
