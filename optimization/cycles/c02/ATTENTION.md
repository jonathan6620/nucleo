# C02 FP32 grid-attention candidate

`attention_candidate.cuh` provides a separate cooperative implementation of
the pinned `flashGridF32<32>`. It changes the assignment of query channels to
threads. It does not change weights, projections, precision, the attention
formula, masking, gating, or residual updates. Its performance and numerical
agreement remain untested on CUDA.

The C01 handoff identifies this attention kernel as about 48% of the N=256
profile and reports 127 registers per thread. The candidate tests whether
lower per-thread storage and smaller shared tiles improve execution. Added
shuffle work, more blocks, and more repeated K/V loads may instead make it
slower. No speed improvement is assumed.

## Host interface and integration

```cpp
cudaError_t c02_attention::launch_f32_32(
    const float* qkvg, const float* bias, int bias_stride,
    const float* mask, float* out, int n, int heads,
    std::size_t r0, std::size_t rows, bool tr, float scale,
    cudaStream_t stream);
```

The header is self-contained and includes CUDA runtime and standard C++
headers only. It does not include the upstream attention headers or depend on
their globals. The caller chooses the baseline or this candidate explicitly
at the existing D=32 FP32 dispatch. Pass the actual native `STREAM`; the
wrapper never substitutes a default stream. It performs no allocation,
synchronization, initialization, or fallback, and returns a launch status.
Asynchronous errors still require the runner's completion checks. A zero-row
call succeeds without a kernel launch after validating its dimensions.

The only intended adapter change is the D=32 FP32 branch of `flashGrid<T>`:

```cpp
if (candidate_enabled) {
  CK(c02_attention::launch_f32_32(
      qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, STREAM));
} else {
  flashGridF32<32><<<g, 64, 0, STREAM>>>(
      qkvg, bias, stride, mask, out, n, heads, r0, tr, scale);
}
```

Keep every other branch and the preceding/following `gridAttention<float>`
operations unchanged. In particular, retain the existing `biasLayoutK`
argument `tr && swapBias` with FP32 scale `1.f`. The candidate consumes that
already prepared bias and performs no additional bias transpose. This covers
both starting attention and the ending attention's swap convention.

Use identical compiler settings for both paths in the same DSO, including
FMA contraction, denormal handling, division, and transcendental settings.
The C01 recipe is `-O1 -std=c++17 --default-stream per-thread -arch=sm_89` with
the same linker/visibility flags. Do not add `--use_fast_math`, reduced-precision
types, TF32, or tensor-core substitutions for this candidate. Runtime precision
and the original strict comparison thresholds stay fixed.

## Layout and arithmetic

| Item | Required interpretation |
| --- | --- |
| `qkvg` | Resident FP32 `[rows, n, 4 * heads * 32]`, contiguous Q, K, V, gate roles per record. Gate bias has already been added upstream. |
| `bias` | Resident FP32 `[heads, n, bias_stride]`, `bias_stride >= n`; query and key indices are local positions `0..n-1`. |
| `mask` | Optional global FP32 `[n,n]`; key `j` uses `[r0+local_row,j]` or `[j,r0+local_row]` when `tr`. |
| `out` | Separate resident FP32 `[rows,n,heads*32]`; no global `r0` offset is applied to this chunk-local buffer. |
| `rows`, `r0` | A valid chunk within `0..n`, with `r0 + rows <= n`. |
| `scale` | The unchanged finite caller scale, normally `1.f / sqrtf(32.f)`. |

Allocations must be large enough, on the active CUDA device, and alive until
stream completion. Output must not alias input storage. The wrapper checks
dimension arithmetic and portable grid limits but does not query allocation
extents or GPU tensor contents. Head width is fixed at 32; other widths retain
the baseline dispatch. The primary evaluation scope is N=128/256 with four
heads; the implementation handles partial query/key tiles without assuming N
is a multiple of 32.

Four consecutive lanes own one query, each holding channels `lane + 4*k`
for `k=0..7`. The query scale is applied before the dot product, as in the
baseline. Each lane accumulates eight products in FP32. Two width-four
shuffles produce `(partial0 + partial2) + (partial1 + partial3)` in the leader.
This replaces the serial 32-term dot accumulation. It can change rounding;
bitwise equality is not promised, and tolerances must not be relaxed.

The leader then performs the same score addition and online softmax update
for each key in ascending order, using `fmaxf`, two `expf` calls, and the
original denominator recurrence. It broadcasts the correction and probability
to the other three lanes. **The two softmax exponentials are evaluated once
per query/key, not four times.** Every output channel uses the original
per-key accumulation order, final division, and sigmoid gate expression.
There is still one gate `expf` per output channel. All keys and all 32 channels
are evaluated; no sparse approximation or arithmetic-precision reduction is
introduced. The cooperative dot adds FP32 reduction operations.

Mask values are accepted exactly when `> 0.f`; other values receive the
original finite `-1e9f` score penalty. An all-masked row consequently retains
the baseline's finite-penalty behavior. It is not replaced with zero output
or an infinite mask. There is no extra query-mask operation.

| Geometry | Pinned FP32 kernel | Candidate |
| --- | ---: | ---: |
| Threads per block | 64 | 128 |
| Queries per block | 64 | 32 |
| Lanes per query | 1 | 4 |
| Key-tile width | 64 | 32 |
| Q/output scalar values per thread | 32 + 32 | 8 + 8 |
| Declared static shared bytes | 17,152 | 8,576 |

The declared array sizes are source properties. Actual register allocation,
spills, occupancy, and runtime require the controlled compiler/GPU measurements.

## Static review and pending execution checks

All 128 threads remain active through every barrier and full-mask shuffle,
including spare query groups. Query groups align within a warp; shuffle width
four confines reduction/broadcasts to that query. The final denominator
broadcast precedes the conditional output store. The two tile barriers protect
shared loads and prevent the next tile from overwriting unfinished reads.
These choices follow CUDA's
[warp-shuffle participation and width rules](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#warp-shuffle-functions).

Static indexing review checked that each live query/channel has one writer,
spare queries never read Q/gate or write output, and padded keys never read K,
V, mask, or bias. The mask's global chunk offset and bias's independent local
query index were traced against the pinned source. The host validation avoids
integer overflow before building the grid or calculating tensor extents.

No CUDA compilation, numerical emulation, GPU execution, or remote work was
performed while creating these files. The local review environment has no
CUDA headers/compiler. Root owns the serial checks: tail/mask/transposed and
nonzero-`r0` probes, baseline/candidate real-block comparisons under unchanged
strict thresholds, interleaved resident timing, and resource/profile inspection.
Include null/all-ones/mixed/all-masked masks, padded bias strides, and changed
inputs in the probe coverage. Preserve failed cases and keep this path optional
unless matched evidence supports promotion.

## Source pins and command record

2026-12-16. Read-only upstream checkout:
`/private/tmp/nucleo-cuda-review-20261216/colabfold-cuda`.

- Commit: `65305ff4581d8ce48e159741ff84da24a31ff04d`.
- cpp pin retained by the parent build: `91cd02173fc13bca227ce3a5d749396fd86a508b`.
- `af3/src/flash.cuh` SHA-256: `d3637ae4c5e7de874bbd8b4f79b99ca936fc65ed6cba1fc638ac5e4deddda9e4`.
- `af3/src/pairtrack.cuh` SHA-256: `3786ea9c6c3339ff19e73e9e67c789035cf734025a2ce639f546ec12adff85c3`.

The baseline kernel is at `flash.cuh:942`; its dispatch is at `flash.cuh:2081`.
Bias layout is at `pairtrack.cuh:1947`, and its FP32 attention call is at
`pairtrack.cuh:2015`. The starting/ending calls remain in
[C01 stack_stage.cu](../c01/stack_stage.cu). The upstream license notice is
retained in the new header. The original files were not modified.

Executed source checks, with the upstream checkout as working directory:

```sh
git rev-parse HEAD
git status --short -- af3/src/flash.cuh af3/src/pairtrack.cuh
```

They returned the pinned commit and no modifications to the two reviewed
headers. They produce terminal output only. Compiler and GPU commands/results
belong to the parent C02 run record after those checks are authorized and run.
