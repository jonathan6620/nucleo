# C21 sigmoid lowering repair

Prepared locally on 16 December 2026; compilation and GPU validation are pending
root audit. C21 changes only the native sigmoid helper, retaining C18's measured
normalization repair and all C17 observations. It does not change GEMMs,
contraction, weight values, gates' surrounding multiplies, BF16 stores, residual
addition, layouts, memory policy or numerical limits. There is no timing claim.

The [C18 result](../c18/export_attempt01/n128_norm_repair/result.json), SHA
`bd015a01b75176c13fb8d937dae36c440246369bd257aa588791e950a921b714`,
made each panel's first input LayerNorm bitwise exact (36/36). All 24 independent
input-LN records are exact; cumulative incoming norms still reflect outgoing
error. Independent gated A differs in 2–7 BF16 values and B in 3–9, out of
2,097,152. The first remaining differing boundary is gated A in all 36 panels.
Final strict equivalence passes 32/36 panels; the four remaining failures are
changed-input cumulative pairs for blocks 0/47 and both masks. Their scaled-max
errors exceed 1e-3 while all final relative RMS values stay below 1e-4
(largest 5.71399e-5).

## Source-matched scalar change

Root recovered all eight existing CuEq forward gated-GEMM variants, 64 files,
without running or compiling a kernel. The [artifact manifest](review_inputs/nucleo-cueq-gated-cache-20261216/remote_files.json)
has SHA
`ebb63a0cf4325b8dbaf372a2ad73d040188e630ddbfac50f32b427a851e974a2`
and records original remote cache root, directories, file sizes and hashes.
Its schema is `{root, directories, files}`. PTX, LLVM/Triton IR, cubins, metadata
and group records are preserved for every variant.

All eight PTX files lower the sigmoid at `gated_gemm_triton.py:192` identically:

1. `sub.f32` from positive zero.
2. `mul.f32` by log2(e), exact FP32 bits `0x3fb8aa3b`.
3. `ex2.approx.f32`, without the `.ftz` modifier.
4. `add.f32` with 1.0.
5. `div.full.f32`, numerator 1.0.

[sigmoid.cuh](sigmoid.cuh) expresses this sequence directly in inline PTX.
C16/C18 used `__expf(-value)` and ordinary CUDA division. These APIs leave
different elementary lowering/rounding semantics; this candidate removes that
difference before attributing the remaining errors to GEMM accumulation.
Whether it removes the observed BF16 mismatches remains a runtime question.
The helper is shared by the existing input and output gates, so both use the
same source-matched sequence. Mask multiplication and final round-to-nearest
BF16 conversion remain outside the helper and unchanged.

[build.py](build.py) first applies the SHA-pinned C18 normalization replacement,
then replaces only the sigmoid span. It proves exact reversal to the C18 header
and requires identical C17 generated run/residual observation bodies before and
after the repair. All 64 gated artifacts, all 32 original normalization artifacts,
both diagnostic result pins and C16–C18 source pins are verified. The receipt
archives original sources, C18 norm, C21 replacement and final generated header;
the upstream native trees and C01/C05 baseline ABI remain unchanged. Existing
outputs are refused, and staging/compile paths are resolved absolutely.

## Diagnostic contract

[compare_sigmoid.py](compare_sigmoid.py) reuses the SHA-pinned C17 `run` function
and changes only the private harness build-receipt validator. The test remains
N128, blocks 0 and 47, outgoing/incoming independently and cumulative pair,
all-one/asymmetric masks, and original/changed/reset inputs. There are 12 cases,
36 panels, 72 mandatory original/native observed-versus-unobserved bitwise
controls and 336 ordered boundary records. No candidate full48 composition is
introduced. Original saved C05 block47 replay, unchanged native48 replay and all
768 operand proofs remain required.

Strict limits stay relative RMS 1e-4 / scaled maximum 1e-3. Per-boundary bitwise
counts, `first_nonbitwise` and `first_strict_failure` show whether the earliest
error moves beyond the gates. If gated differences remain, the next diagnostic
must compare the actual original fused FP32 accumulators with native projection
buffers under a no-change observation control; a substitute Torch GEMM is not
evidence of the original fused accumulator. No such instrumentation is included
in this scalar-only candidate.

C17's six reusable snapshot planes remain 24 MiB; there are no new buffers or
raw-tensor archives. Stable native/C16/Torch allocation tokens, no VMM/short-pair
path, unchanged BF16-reduction flag, exclusive process, no allocator retry/OOM
and at least 1 GiB free headroom remain required. Statistics are streamed to CPU
outside any timing window. No timing or resident trace is claimed.

Result schema is `nucleo_c21_triangle_sigmoid_diagnostic_v1`.
`diagnostic_controls_passed=true`, `status=completed`, exit 0 identify a completed
controlled diagnostic independently of `candidate_equivalent` / `equivalent`.
A failed observation/replay/resource/execution control yields `status=failed`,
exit 1. Root selects any subsequent repair or expanded shape test.

## Commands

Stage the frozen C16–C18 sources/results and both recovered evidence trees as
well as C21. Use the existing pinned C16 toolchain after root audit:

```sh
# cwd: plans/full-intron-folding/nucleo_native_path_20261216
CUDA_VISIBLE_DEVICES='' cycles/c03/.venv/bin/python cycles/c21/build.py \
  --output "$PWD/cycles/c21/build_receipts/attempt01"
```

`--verify-only` checks source/evidence/reversal without compilation or staging;
`--stage-only --output ABSOLUTE_NEW_PATH` creates an isolated source bundle only.
The builder accepts the same `--native-source` / `--cpp-source` options as C18.

```sh
# cwd: study directory; independently pin the new build receipt in root manifest
cycles/c03/.venv/bin/python cycles/c21/compare_sigmoid.py \
  --library cycles/c21/build_receipts/BUILD/stack_stage.so \
  --build-receipt cycles/c21/build_receipts/BUILD/build.json \
  --build-sha256 FROZEN_BUILD_RECEIPT_SHA \
  --states cycles/c02/prepared/stack_states.pt \
  --weights cycles/c02/prepared/weights48 \
  --capture cycles/c01/prepared/capture.pt --tokens 128 --output NEW_OUTPUT
```
