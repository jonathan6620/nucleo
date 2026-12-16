# C17 triangle arithmetic localization

Local implementation, 16 December 2026. No build or GPU execution yet. C16's
strict triangle comparisons failed after its operand and saved replay controls
passed. C17 locates the earliest observable divergence; it changes no arithmetic
or numerical threshold and makes no timing claim.

The first scope is N128 only, blocks 0 and 47, outgoing/incoming independently
and their cumulative pair, all-one and asymmetric masks, and original/changed/
original-reset panels. This is 12 cases, 36 panels and 72 required observation
controls: each arm's tapped/profiled result must equal its own untapped result
by raw BF16 bytes. C16's saved C05 native48 replay, original/native block47 stage
replays, 768 operand descriptors, original source/binary pins, one warm outer AMP
scope and resident resource guards remain in the reused setup. No new trained
48-layer candidate composition is tested.

## Observations

[build.py](build.py) preserves C16, C01/C05 and all upstream native headers. It
generates a second run body from the exact C16 function, adding only snapshot
copies and a residual epilogue clone with one extra store of the already-rounded
BF16 update. Reversing these observations must recover both original function
bodies byte-for-byte. The untapped C16 API stays available in the same DSO,
sharing the original prepared weights, scratch, cuBLAS handle and workspace.

[triangle_taps.cuh](triangle_taps.cuh) adds three exports:

- `native_stack_triangle_bf16_tap_bind(uint64_t descriptors[12], 12, 128, stream1)`:
  bind six caller-owned, non-overlapping CUDA BF16 planes, each 128x128x128.
  Descriptors alternate pointer and element count. Bind once after C16 prepare,
  outside observation calls; retain the tensors until all queued work completes.
- `native_stack_triangle_bf16_tap_run(z, mask, 128, block, incoming, stream1)`:
  execute the observed path. Copies use the same legacy stream and allocate no
  native storage. `z` is updated exactly as for the untapped call.
- `native_stack_triangle_bf16_tap_stats(out, 9)`:
  schema, bound, N, binding count, pointer token, C16 owner token, observed run
  count, copy count and copied bytes. The first six fields stay fixed after bind.

The six planes are input LN, gated A, gated B, contraction, output LN and the
pre-residual update. A/B/contraction use [C,N,N]; the others use [N,N,C]. They add
25,165,824 bytes (24 MiB) of Torch-owned GPU storage. There are five complete
D2D snapshot planes per call plus the update's epilogue store. The normal final
pair supplies the seventh boundary, residual addition.

[observers.py](observers.py) observes the unchanged original implementation with
a scoped `sys.setprofile` callback. The second `layer_norm_transpose` call exposes
the contraction input; `_tri_mul_update` retains input LN, A/B, output LN and its
returned update until return. The observer copies these to CPU immediately,
before Nucleo's subsequent residual add mutates the returned tensor. It chains
and restores the existing backend-audit callback, changes no original function,
method, global binding or kernel, and retains no extra GPU activation owners.
Profiling and copies are diagnostic overhead; they are never timed.

The original fused GEMM does not expose its FP32 accumulators as Python tensors.
C17 compares its actual fused BF16 boundary, not a substitute `F.linear` result.
A later targeted primitive diagnostic may be justified by the first differing
boundary. Cumulative incoming results include any outgoing error; independent
incoming starts from identical original inputs and is the corresponding local
control.

## Reporting and execution

Every ordered boundary reports unchanged 1e-4 relative-RMS / 1e-3 scaled-max
checks, raw-bitwise equality, differing BF16 value/bit counts and fractions.
`first_nonbitwise` and `first_strict_failure` are separate fields: early rounding
changes may be below the strict limits or affect later BF16 rounding. Statistics
are computed one panel at a time and CPU snapshots are discarded. No raw tensor
sets are archived. The JSON contains 336 boundary records plus 36 final errors.

Stable native allocation/generation/releases, C16 resources, C17 bindings and
Torch device-allocation counters are required after warming both observation
modes. Preserve the original BF16-reduction flag, no VMM/short-pair path, no
allocator retries/OOM, exclusive GPU process and at least 1 GiB free headroom.
No trace or speed comparison is part of this diagnostic: its deliberate D2H
copies would violate a resident timing window.

Build only after root authorization, in the same pinned toolchain as C16:

```sh
# cwd: study directory; CUDA_HOME/CXX and header environment as in C16
CUDA_VISIBLE_DEVICES='' cycles/c03/.venv/bin/python cycles/c17/build.py \
  --output cycles/c17/build_receipts/attempt01
```

The builder uses fresh `build_receipts/<timestamp>/` directories, archives every
input/generated file and refuses existing output paths. `--verify-only` performs
local hash/reverse-transform checks; `--stage-only` additionally writes an
isolated source bundle without compiling. No upstream or C16 file is changed.

```sh
# cwd: study directory; exact source/environment/inputs pinned by root manifest
cycles/c03/.venv/bin/python cycles/c17/compare_intermediates.py \
  --library cycles/c17/build_receipts/BUILD/stack_stage.so \
  --build-receipt cycles/c17/build_receipts/BUILD/build.json \
  --build-sha256 FROZEN_BUILD_RECEIPT_SHA \
  --states cycles/c02/prepared/stack_states.pt \
  --weights cycles/c02/prepared/weights48 \
  --capture cycles/c01/prepared/capture.pt --tokens 128 --output NEW_OUTPUT
```

The capture path must identify the same cropped bundle pinned by C16; use its
actual staged path in the run manifest. Completion with all observation and
residency controls returns `diagnostic_controls_passed: true`, status `completed`
and exit 0 even if
`candidate_equivalent`/`equivalent` is false. That means localization completed,
not that C16 became equivalent. An observation, replay, source or resource
failure returns status `failed` and exit 1. Root owns audit, build and serial GPU
dispatch; N256/N257 remain deferred until the mechanism requires them.
