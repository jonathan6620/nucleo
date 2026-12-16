# C12 original-transition precision control

Prepared 2026-12-16. This is a controlled hybrid experiment: retain the C05
native implementation and replace only each block's pair transition and its
residual addition with the pinned original BF16 implementation. It tests whether
that replacement is sufficient for the existing whole-stack numerical contract.
It does not establish that a BF16 weight cast alone fixes the native kernels.
There is no native source change in C12; a native BF16 transition implementation
waits for this result.

For each of the 48 genuine, ordered trained blocks:

1. Run native stages 0–3: outgoing/incoming triangle multiplication and the two
   triangle attentions.
2. Execute `z.add_(block.pair_transition(z))` using that block's original FP32
   parameters, evaluation mode, `no_grad`, and the common outer CUDA BF16
   autocast scope. Both the update and residual boundary are BF16.
3. Run native stage 5: single attention and single transition, including their
   original native residual behavior.

Use the [unchanged C05 stage ABI](../c05/precision_api.cuh), selector 0,
`fast=1`, `tf32=1`, and explicit CUDA legacy-default stream handle 1. Original
fused LayerNorm remains on that stream. Native pair storage is BF16; native
single storage remains FP32. The final single conversion into a preallocated
BF16 output remains inside the operation. The original reference preserves
BF16 single states throughout. This existing single mismatch is retained;
these Pairformer pair updates do not consume the single state.

## Why isolate this stage

[C05 N128](../c05/export_attempt01/n128_diagnostic/result.json) and
[C05 N256](../c05/export_attempt01/n256_diagnostic/result.json) start every
last-block prefix comparison from the identical original block-47 input:

| Tokens | Pair RMS error after attention2 | After pair transition | Absolute RMS error, before → after |
| --- | --- | --- | --- |
| 128 | 0.12580% | 0.86214% | 0.13831 → 0.36540 |
| 256 | 0.13186% | 0.90702% | 0.14838 → 0.37447 |

These are cumulative local-stage comparisons, not isolated transition errors.
The final reference transition also reduces pair signal RMS, which increases
relative errors. Replacing only the last block with original did not recover
the whole-stack gate; C12 therefore replaces this stage in every block.

C03 whole-stack pair RMS error was 1.70744% / 1.81242% at N128/N256. The rejected
C06 three-epilogue intervention remained at 1.77210% / 1.85608%; it is not part
of C12. See [C06 N128](../c06/export_attempt01/n128_d48/result.json) and
[C06 N256](../c06/export_attempt01/n256_d48/result.json).

## Confirmed arithmetic mismatches retained outside the replacement

Source line numbers refer to the immutable native headers recorded in
[C05 build provenance](../c05/build.json) and the pinned original source.

| Boundary | Original BF16/CuEq behavior | Native mixed behavior and source sites |
| --- | --- | --- |
| Projection weights and operands | Autocast GEMMs and CuEq gated GEMMs use BF16 operands/weights. | `Wh()` creates FP16 mirrors (`common.cuh:2582–2596`); packed MMA is explicitly `f32.f16.f16.f32` (`flash.cuh:48–53`). Existing `Wbf()` is not a drop-in replacement for these half pointers/instructions. |
| LayerNorm output/affine | Original attention/transition LN casts affine parameters to input BF16 and emits BF16 (`layer_norm.py:135–161`). CuEq triangle LN instead keeps supplied FP32 affine parameters and emits BF16. | Native fused LN uses FP32 affine parameters and writes FP16 scratch (`fusedtriangle.cuh:170–192`); its reduction differs from original fused LN's Welford reduction. Globally rounding every affine parameter would also change the CuEq contract. |
| Pair-transition intermediate rounding | Original evaluation rounds the two projections, SiLU, their product, and output projection separately to BF16 (`modules/primitives.py:229–237`), then adds the BF16 update to BF16 pair state. | Native keeps input projection accumulators FP32, evaluates SiLU/product together, and packs FP16 for the output GEMM (`fusedtransition.cuh:194–205`). `sigmH` uses `tanh.approx` (`common.cuh:2679–2684`). C12 replaces this entire operator boundary. |
| Triangle gates and output | CuEq gated GEMMs retain FP32 accumulators through sigmoid/product, then store BF16; the BF16 update precedes the separate residual add. | Native normalized projection operands and stored gate logits are FP16; the final gate uses `sigmH` (`fused256.cuh:306–307,414–427,537–545`). CuEq does not require additional BF16 casts between its fused GEMMs and gate. |
| Attention/gating | BF16 Q/K/V and gate projection; projected bias promoted to FP32; CuEq returns BF16 attention output; sigmoid and gated multiply each round to BF16 (`triangular/layers.py:393–424,485`). | FP16 Q/K/V/gate, FP16 bias rounded after `LOG2E` scaling, and FP16 gathered output (`pairtrack.cuh:1844–1906`, `fusedtriangle.cuh:1272–1275`). Flash combines attention normalization and gate before its FP16 store (`flash.cuh:918–920`). |
| Residuals | BF16 pair update followed by BF16 residual addition; single residual remains BF16. | Pair epilogues combine the FP32 update with the residual before final BF16 storage; single state stays FP32 (`trunk.cuh:2327–2342`). C06's three final-update casts did not suffice. |

Changing only native weight mirrors cannot reproduce all these boundaries.
The hybrid control leaves the other native operators untouched, so a pass would
support this particular replacement under the tested inputs and mixed limits;
it would not establish arithmetic identity or prove a smaller native patch.

## Fixed controls and decision rule

- Preserve the actual checkpoint, all 48 distinct ordered states, real captured
  BF16 inputs, N128/N256 crops, backend settings, and original/changed/original
  panels. No tolerance relaxation or synthetic weight substitution.
- Require the unchanged native and original full 48-block outputs to reproduce
  their saved C05 outputs bitwise before interpreting the hybrid result.
- From identical inputs, require bitwise equality of unchanged full-native ABI
  execution and native execution split at the hybrid's stage boundaries.
- Require a **bitwise original-transition subcontrol**: the hybrid helper's
  BF16 transition plus residual must reproduce the corresponding pinned
  original reference stage output from identical original post-attention2
  state. Preserve evaluation chunking, layout and dtype. Repeating the same
  helper twice alone is not this reference control.
- Both final single and pair tensors must be finite and satisfy the unchanged
  parent mixed limits: relative RMS ≤ 0.01 and scaled maximum ≤ 0.05. The
  denominators are respectively reference RMS and maximum absolute reference
  value, each floored at `1e-12`, as in C03/C05. Record exact equality too; full
  hybrid bitwise equality is not the mixed acceptance rule.
- Timings are eligible only after all numerical and dispatch controls pass.
  Warm every executed shape/operator outside measurement; reset both arms
  outside timing and discard outputs consistently. Preserve resident masks,
  native scratch/generation/release tokens, inactive VMM, no short-pair fallback,
  zero allocator retry/OOM deltas and at least 1 GiB observed free memory.
  Keep the separate residency trace and driver-visibility accounting.

A failed hybrid gate means the remaining native boundaries still require
attention; it does not authorize progressively relaxing the contract. A pass
permits assessment of the measured hybrid cost. It does not predict native
BF16-port speed or end-to-end folding speed.

## Pins

- C05 `stack_stage.so`: `2501fee346a67b6860a6d4bc60397491174155370005a37b56886f88cd97d8b8`.
- C05 `precision_api.cuh`: `74f5675a21935868fd7abdb200182c790f4cbac357dfc542b3a762964aa5809d`.
- Native revision: `65305ff4581d8ce48e159741ff84da24a31ff04d`; CPP headers:
  `91cd02173fc13bca227ce3a5d749396fd86a508b`. Individual source hashes are in C05 build provenance.
- Original Nucleo revision: `030a0045a32b4961a38cdaddc690b4726255287a`.
  `modules/primitives.py` SHA256: `1445d760753f4eb58d68344980d6fefd467c081bbbaa665e3a1293c1f75452ef`;
  `modules/pairformer.py`: `e29d78e40d624488a266cecdb896aa7d01a8f414cafbaac6e27ba4455abdf544`;
  `layer_norm/layer_norm.py`: `ec749e68f172d196c2bf0e79e61f58b6dc08632e85241176daf708b956cc2e13`.
- CuEq 0.9.1 public triangle facade SHA256:
  `23cab9b50a655f79472def74b2c07e76ca72b8e5d980b876aa4444e1f4b56b9c`.
  It forwards normalization affine parameters unchanged. The ops gated-GEMM
  wrapper explicitly casts GEMM inputs/weights to autocast dtype; its source
  SHA256 is `cb7180436602ac2278b3a8fc03bf1e3136cd17ef34885e097ce375717d93e87e`.

This preparation used local source/result inspection only. The root controller
owns the experiment audit, dispatch and any subsequent GPU interpretation.
