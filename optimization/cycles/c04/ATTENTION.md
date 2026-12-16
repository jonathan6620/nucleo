# C04 bounded FP32 GEMM attention

This optional candidate replaces only the D=32 FP32 `flashGridF32<32>` call.
It packs scaled Q, K and V, submits two strict FP32 batched GEMMs, and computes
bias/masking, stable softmax and the final sigmoid gate in CUDA kernels.
The original projections, trained weights, bias layout, residuals and all
other precision/width branches remain outside this intervention. C02 is
preserved. C04 has not been compiled or executed on a GPU at this handoff.

## Evidence and the change being tested

The C02 N256 attention [trace](../c02/export_attempt01/n256_attention/trace.json)
contains two baseline `flashGridF32<32>` kernels totaling **29.660226 ms**
and two cooperative C02 kernels totaling **34.960025 ms**. These are one
profile's kernel durations, not repeated timing estimates. The corresponding
[result](../c02/export_attempt01/n256_attention/result.json) reports matching
outputs under its fixed checks, with median whole-block GPU times of
62.686207 ms for baseline and 66.001408 ms for C02. The parent reports paired
speed ratio 0.938. The cooperative thread assignment therefore did not remove
the useful bottleneck in this trial.

C04 replaces the serial per-query online recurrence with a parallel maximum
and sum reduction, one `expf` per query/key, and library FP32 matrix products.
One warp owns a softmax query, with eight queries per 256-thread block. It
adds packing, explicit score traffic, more launches and bounded scratch memory.
These costs are included in the candidate operation. A speed improvement is a
hypothesis for the controlled test, not a result of this source review.

## API and exact integration

```cpp
std::size_t c04_attention::workspace_floats(
    int n, int heads, std::size_t rows);

cublasStatus_t c04_attention::configure_handle(
    cublasHandle_t handle, cudaStream_t stream,
    void* library_workspace, std::size_t bytes);

cudaError_t c04_attention::launch_f32_32(
    const float* qkvg, const float* bias, int bias_stride,
    const float* mask, float* out, int n, int heads,
    std::size_t r0, std::size_t rows, bool tr, float scale,
    cudaStream_t stream, cublasHandle_t handle,
    float* workspace, std::size_t supplied_floats,
    cublasStatus_t* blas_status = nullptr);
```

The original argument order is retained, followed by explicit resources.
The header includes CUDA runtime, cuBLAS and standard C++ headers only. It
does not include pinned native headers or refer to their globals. No handle
creation, allocation, copies to the host, synchronization or fallback is issued
directly by `launch_f32_32`. It returns a CUDA status; the optional final pointer
preserves the exact cuBLAS status on a library failure. The caller must also
check asynchronous errors at the established completion boundary.

The adapter owns a **separate** cuBLAS handle, distinct from native `H`, and
a 4 MiB device library workspace. Create and configure them before warmup,
capture or timing, using the native allocation mechanism so residency audits
include them. For example, in adapter setup, with `attention_handle` retained
by the DSO owner:

```cpp
CB(cublasCreate(&attention_handle));  // once per owned adapter/device
constexpr std::size_t lib_bytes =
    c04_attention::kRecommendedBlasWorkspaceBytes;
float* lib_work = scratch<float>("c04.attention.blas", lib_bytes / sizeof(float));
CB(c04_attention::configure_handle(attention_handle, STREAM, lib_work, lib_bytes));
```

`configure_handle` sets the explicit stream, then the caller-owned library
workspace, host alpha/beta mode, pedantic math and disallowed atomics. Its
workspace pointer must be 256-byte aligned and retained. Reconfigure **outside
capture/timing** after every stream change; then warm that stream and shape.
`cublasSetStream` resets the library workspace, so setting the user workspace
after the stream is essential. The launch wrapper checks the stream, scalar
pointer mode and math mode; it does not repair them silently.

For the optional D=32 FP32 dispatch only:

```cpp
const std::size_t count = c04_attention::workspace_floats(n, heads, rows);
if (rows != 0 && count == 0) throw std::runtime_error("Unsupported C04 dimensions");
float* work = rows ? scratch<float>("c04.attention.data", count) : nullptr;
cublasStatus_t blas_status = CUBLAS_STATUS_SUCCESS;
CK(c04_attention::launch_f32_32(
    qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale,
    STREAM, attention_handle, work, count, &blas_status));
```

Use the native scratch helper during setup/warmup for the maximum required
count. Subsequent calls may only reuse those addresses; the snippet's scratch
lookup must not allocate, grow or evict during capture or timing. Preserve the
baseline dispatch in the other runtime branch of the same DSO. Keep
`biasLayoutK(..., tr && swapBias, ...)` unchanged: C04 consumes its already
prepared bias and never transposes it again. Keep the original compiler flags
and FP32 comparison thresholds, with TF32 off and no `--use_fast_math`.

Warm the complete operation, including every full and tail batch GEMM, before
profiling or capture. Retain the handle, both scratch allocations, native
module and tensor owners for the complete graph lifetime. Serialize all uses
of these resources. Invalidate and rebuild graphs before any shape, precision,
checkpoint, depth, stream-resource binding or native scratch-pool growth
change. Close graphs and wait for outstanding work outside timing before
destroying the handle or releasing its workspaces. Do not capture the original
Nucleo reference.

## Layout, arithmetic and bounded memory

| Input | Required interpretation |
| --- | --- |
| `qkvg` | Resident FP32 `[rows,n,4*heads*32]`; Q, K, V and gate roles per position, upstream gate bias already applied. |
| `bias` | Resident FP32 `[heads,n,bias_stride]`, `bias_stride >= n`; already arranged for the upstream swap convention. |
| `mask` | Optional global FP32 `[n,n]`; key `j` uses `[r0+row,j]`, or `[j,r0+row]` for `tr=true`. |
| `out` | Separate resident FP32 `[rows,n,heads*32]`, chunk-local with no additional `r0` offset. |
| `rows`, `r0` | `r0 + rows <= n`; nonempty buffers disjoint from both workspaces and alive through completion. |
| Supported scope | `1 <= n <= 4096`, D=32, valid positive head count; primary measurements N128/256 with four heads. |

The optional mask accepts a value exactly when it is `> 0.f`; all other
values receive the original finite `-1e9f` penalty. No additional query mask
or forced-zero all-masked-row behavior is introduced. Tails and padded bias
strides are handled without reading padded Q/K/V, mask or bias entries.

Packing orders matrices by `batch = local_row * heads + head`. Each Q value
is multiplied by the original FP32 scale before the QK dot product. Both GEMM
alpha values are 1 and beta values are 0. The row-major/column-major identities
used by the two calls are:

```text
scores[query,key] = Q_scaled[query,:] dot K[key,:]
cuBLAS column-major: scores^T = K * Q_scaled^T

E[query,key] = expf((scores + bias + finite_mask)[query,key] - row_max)
denominator[query] = FP32 tree_sum(E[query,:])

product[query,channel] = sum_key E[query,key] * V[key,channel]
cuBLAS column-major: product^T = V^T * E^T

out = (product / denominator) * (1 / (1 + expf(-gate)))
```

The denominator division stays after PV, as in the baseline. All values,
weights entering these operations, GEMM inputs, accumulators, outputs and
coefficients remain FP32. `CUBLAS_COMPUTE_32F_PEDANTIC` is supplied explicitly
for both GEMMs; no `FAST_*` mode, reduced dtype or quantization is used.
The library reduction order and global-max softmax replace the baseline's
serial dot/PV order and online rescaling recurrence. Rounding can therefore
differ; bitwise equality is not claimed and tolerances must not be relaxed.

The workspace contains a score slab reused in place for E, packed Q/K/V,
packed product and denominators. For batch capacity `B` it uses
`B*n*(n+129)` floats. `B` is bounded by both **64 MiB of scores** and
**128 MiB total attention scratch**. Chunk boundaries may split an outer
row's heads; the mapping retains the correct global mask row and local bias
head. Each chunk completes its five submissions on the same stream before
the next chunk reuses the slab. No CUDA synchronization is inserted.

| N, four heads, `rows=N` | Batch capacity | Chunks | Score MiB | Attention scratch MiB |
| --- | ---: | ---: | ---: | ---: |
| 128 | 512 | 1 | 32 | 64.25 |
| 256 | 256 | 4 | 64 | 96.25 |
| 1434 | 8 | 717 | 62.75500 | 68.40033 |

Add the separate 4 MiB library workspace to these amounts. The large chunk
count at N1434 is a known limitation; memory safety beyond N256 does not
establish useful production performance. Host sizing returns zero for invalid
dimensions or zero rows. A valid zero-row launch succeeds without resources
or work. Unsupported dimensions return an error rather than a hidden fallback.

CUDA 12.8 documents [pedantic compute modes, user workspaces and graph capture](https://docs.nvidia.com/cuda/archive/12.8.0/cublas/index.html).
Host scalar coefficients are captured by value. Providing a user workspace
also avoids relying on cuBLAS's default workspace pool; the matched residency
trace must still verify the actual loaded library's behavior. The wrapper
cannot query allocation extents, confirm workspace ownership, or observe a
later external replacement of the configured library workspace.

## Static review and pending controlled checks

Source review traced the QK and PV transpose identities, each destination's
single writer, chunk/head/global-mask indexing, dimension arithmetic and full
warp participation. Spare softmax warps return uniformly before shuffles;
live warps keep every lane active even when `n < 32`. Each lane rereads its own
score writes, and separate chunks cannot overlap execution on the same stream.
The denominator is written by lane zero after the warp reduction.

No CUDA compiler or local CUDA headers are available in this authoring
environment. No fabricated CUDA stubs, numerical emulation or GPU tests were
used. Root owns compilation and serial execution: first the existing tail,
nonzero-r0, transposed/swap, padded-stride, null/mixed/all-masked and changed-input
probe against immutable baseline; then real N128/256 block equivalence under
unchanged strict tolerances and interleaved whole-operation timing. Keep
packing, GEMMs, softmax and gate/scatter within that measured operation.
Inspect native/Torch allocation deltas and complete available runtime/driver
events; a clean partial trace alone does not prove unseen API residency.

## Source and command record

2026-12-16. Baseline native commit:
`65305ff4581d8ce48e159741ff84da24a31ff04d`; cpp pin:
`91cd02173fc13bca227ce3a5d749396fd86a508b`.
Pinned `af3/src/flash.cuh` SHA-256:
`d3637ae4c5e7de874bbd8b4f79b99ca936fc65ed6cba1fc638ac5e4deddda9e4`.
The baseline kernel starts at line 942 and FP32 dispatch at line 2081.
Only the new C04 header and this document are delivered by this subtask.

Trace inspection, working directory
`/Users/jward/code/geneweaver-protein-dna`, input shown below, output terminal
only (no regeneration or modification of C02 deliverables):

```sh
python3 - <<'PY'
import collections, json
from pathlib import Path
p = Path('plans/full-intron-folding/nucleo_native_path_20261216/cycles/c02/export_attempt01/n256_attention/trace.json')
totals = collections.defaultdict(lambda: [0, 0.0])
for event in json.loads(p.read_text())['traceEvents']:
    if event.get('cat') == 'kernel' and ('flashGridF32<32>' in event['name'] or 'c02_attention::' in event['name']):
        totals[event['name']][0] += 1
        totals[event['name']][1] += event['dur']
for name, (count, microseconds) in totals.items():
    print(name, count, microseconds / 1000, 'ms')
PY
```

CUDA build commands and results will be recorded by root with the pinned
adapter/compiler inputs when the serial controller executes C04.
