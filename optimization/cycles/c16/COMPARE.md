# C16 isolated triangle comparison

This harness tests the frozen [BF16 triangle prototype](IMPLEMENTATION.md) against
original Nucleo BF16/CuEq 0.9.1 at N128, N256 and N257. Each token count is a
separate process. Only the candidate DSO is loaded; its byte-preserved C01/C05
ABI supplies the unchanged native replay. There is no candidate 48-block
composition, sampler, complete-forward, full-size or speed claim at preparation.
Root owns CUDA compilation, experiment admission and serial GPU execution.

From the study directory on Dell, using the existing C03 environment and original
LayerNorm cache, the command for a newly admitted N128 cell is:

```sh
NUCLEO_KERNEL_CACHE="$PWD/cycles/c03/layernorm_cache" \
PYTHONPATH="$PWD/cycles/c01/nucleo_source" \
cycles/c03/.venv/bin/python cycles/c16/compare_triangle.py \
  --library cycles/c16/stack_stage.so \
  --build-receipt cycles/c16/build.json \
  --build-sha256 <independently-pinned-build-json-sha256> \
  --weights cycles/c02/prepared/weights48 \
  --states cycles/c02/prepared/stack_states.pt \
  --capture cycles/c01/prepared/capture.pt \
  --tokens 128 --output cycles/c16/export_attempt01/n128_triangles
```

Use `--tokens 256` and a fresh output directory for N256. N257 additionally
requires `--full-capture cycles/c01/capture.full.pt`; its hash must be
`f22f07e7b879679f2bf7d4ff8661854fbca139ea91231dcb34f61cde2f5d8b47`.
The original CUDA/toolchain environment setup remains the existing C03/C05
setup. No installation or new environment is requested. The build-receipt hash
must come from root's frozen manifest; the harness does not accept a changed
receipt by recomputing the expected pin itself. Output directories must not exist.

## Inputs, replay and stage cases

All 48 distinct original checkpoint blocks remain resident in the native DSO;
only original blocks 0 and 47 are instantiated on CUDA. Original parameters stay
FP32 and unchanged. The ordered state file, genuine native weight export and
actual BF16 captures use the existing C03/C12 provenance checks. The C16 build
receipt must match the frozen three candidate source hashes, preserved C01/C05
prefix, native/cpp tree digests, compiler settings and actual DSO hash/size.
Original Nucleo, CuEq source files, versions and fused-LayerNorm binary are pinned.

The controls are deliberately distinct:

| Control | Input and required result |
| --- | --- |
| Preserved native48 replay | Run the unchanged same-DSO C05 ABI once over all 48 genuine blocks on the captured first-block input. Require bitwise pair and final BF16 single equality with saved C05 `native_full48.pt`. This verifies preserved behavior, not equivalence of the known native baseline to the original model. |
| Saved original block47 stage replay | Start from saved `original_prefix47.pt`; call pinned C05 `reference(..., stop=1/2)` with original block47. Require bitwise equality with saved original outgoing/cumulative-two-triangle results and exact CuEq backend counts. This is not a current original48 replay. |
| Saved native block47 stage replay | From that identical original prefix, use same-DSO native stages `first=0,count=1/2`. Require saved native pair and raw FP32 single equality. |
| Candidate stage comparison | For blocks0/47, compare outgoing alone, incoming alone and outgoing-then-incoming. Each starts afresh from its declared original input; independent incoming does not inherit outgoing. |

N128/256 replay uses the corresponding saved C05 diagnostic. N257 performs its
baseline replay at N256 outside timing. N128/256 candidate block47 uses saved
original prefix47; block0 uses the actual cycle-zero capture. At N257, both
blocks use the actual 257-token first-block crop with their own trained weights:
block47 is explicitly an execution/tail test, not a newly computed prefix47.
No padding or synthesized trained weights are used.

Every candidate stage has original/changed/original-reset panels with all-one
and asymmetric binary masks. The changed input is `BF16(FP32(z) * 0.97)` and
must differ from its original. Both arms' changed outputs must also differ;
original/reset outputs must be bitwise identical per arm. The asymmetric mask
is `((17*i + 7*j) % 11 != 0)`, with diagonal one; it is verified asymmetric and
nontrivial. Original all-one execution uses its production `mask=None` route;
the explicit asymmetric mask is shared with the candidate.

There are 36 numerical comparisons per token cell: two blocks × two masks ×
three stages × three panels. Every candidate/reference result uses unchanged
strict relative RMS `1e-4` and scaled maximum `1e-3` gates, with bitwise equality
reported separately. All declared cases are recorded before the numerical
verdict. Failure skips timing and trace; no tolerance or precision adjustment
is permitted to obtain a timing result.

## Operand and residency proof

Preparation calls `native_stack_triangle_bf16_prepare(257,4096,stream=1)` once.
The required inventory is 384 BF16 matrices (18,874,368 logical bytes), 384 FP32
affine arrays and 81,265,664 requested scratch bytes. All 768 operand descriptors
are audited. The already-loaded CUDA runtime copies each resident address into
a Torch-owned CUDA buffer; expected values come from original FP32 checkpoint
tensors uploaded to CUDA, then explicitly cast to BF16 where appropriate.
The input matrices are interleaved and the incoming A/B swap is reproduced
exactly; output matrices are transposed; LayerNorm affine arrays remain FP32.
Every comparison is bitwise and occurs outside timing. Temporary GPU proof
buffers are deleted; only scalar receipts and addresses remain in the report.

The whole comparison uses one outer `no_grad()` / BF16 autocast scope, including
original warmup. Operand checks temporarily disable autocast for explicit casts.
The original Torch BF16-reduction setting is recorded and never changed. The
candidate's separate cuBLAS handle disallows reduced-precision reductions; this
is a declared difference requiring numerical proof, not a reason to modify the
original. TF32 remains enabled for the original production baseline.

All native baseline stages are warmed by the replay, then C16 prepares its
mirrors/scratch. Both original/candidate arms warm every declared block, stage
and mask before counters are frozen. C16's four `(N,block,direction)` identities
must already be seen. Only the enqueue counter may grow afterward; allocation,
mirror, pointer, invalidation and unique-shape counters must remain fixed.
Existing native scratch/generation/release counters, inactive VMM and no
short-pair fallback are checked alongside unchanged Torch device-allocation/free
counters and zero retries/OOMs. NVML samples every 50 ms plus synchronized checks
require at least 1 GiB free and no other compute PID. This is sampled evidence,
not a claim of continuous monitoring.

There is one resettable GPU pair holder per arm, with CPU inputs and gold
snapshots. The operation pops its input from the holder before dispatch and
stores the actual returned CuEq tensor, avoiding a hidden persistent reference
to the previous input. All input resets, output snapshots, metrics, operand
copies, source checks and synchronizations used for validation stay outside
measured operations. There are no graphs, activation caches, C08/C10 adapters,
C13 storage conversion, paging, or model offloading.

## Measurements and artifacts

Only after every numerical/replay/operand/resource control passes, measure six
alternating original/candidate pairs for each of the six block/stage cases.
These are six technical rounds per comparison, not 72 independent replicates.
Timing uses original inputs and all-one masks. Report CUDA-event and wall
medians, within-round speed ratios, and allocated/reserved peaks. A separate
bounded trace runs one block47 cumulative triangle pair per arm; the reused C08
trace audit requires both kernel ranges and excludes allocation/free, paging,
and host-device transfer events inside them. Resets remain outside annotation
windows.

`result.json` includes source/build/input pins, saved replay receipts, operand
proof, all numerical panels, changed/reset controls, sampled resource checks,
per-case timings and trace audit. Success is `status="completed"`,
`equivalent=true`, `numerical_gate_passed=true`. Numerical failure is
`status="numerical_failure"` with no timings; an integrity/resource exception
is `status="failed"`. Exit codes are 0, 2 and 1 respectively. `trace.json` exists
only after successful numerical admission and profiling. The original evidence
and any failed attempt remain immutable.

Local preparation validation: Ruff lint/format, strict mypy with unavailable GPU
imports skipped, source/receipt-schema checks, and independent review of ABI,
operand mapping, buffer ownership, controls and timing boundaries. CUDA/runtime
validation is pending root's admitted serial run.
