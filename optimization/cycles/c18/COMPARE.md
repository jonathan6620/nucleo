# C18 LayerNorm arithmetic repair

Prepared locally on 16 December 2026. Compilation and numerical execution are
pending root audit. This is an arithmetic repair and diagnostic, with no timing
or full-stack equivalence claim. The numerical limits remain relative RMS 1e-4
and scaled maximum 1e-3.

The controlled [C17 result](../c17/export_attempt01/n128_intermediates/result.json)
first differs at input LayerNorm in all 36 panels. Independent input LayerNorm
outputs differ in 23–95 of 2,097,152 BF16 values, with relative RMS
8.58e-6–2.50e-5. Errors later accumulate; the largest final residual RMS is
1.5687e-4. Observation controls passed, so the diagnostic copies did not change
either arm. The pinned result SHA is
`6b98bffc2cf3d526c3b0892810f2eea45c918e27b552e0156c9e0752f64dcc06`.

## Intervention and evidence

[norm128.cuh](norm128.cuh) replaces only the C16 normalization function and its
private arithmetic helpers in an isolated build copy. Its launch geometry,
input/output layouts, FP32 affine parameters and BF16 output boundary are
preserved. Projection, contraction, gating, residual addition, weight mappings,
scratch, streams and the original C01/C05 native ABI are unchanged.

The implementation follows the recovered CuEq 0.9.1 / Triton 3.4.0 sm89 compiled
LayerNorm artifacts, rather than assuming that algebraically equal reductions
round alike. All four variants and their original remote cache paths are retained
under [review_inputs](review_inputs/nucleo-cueq-ln-cache-20261216/remote_files.json).
The manifest SHA is
`be858facbc4d3e1158a28dc19eabfd82ea6e76189be871e4b1117f459477a8f4`.
It pins all 32 recovered files by size and SHA, including PTX, LLVM/Triton IR,
metadata, cubins and group records. These were copied from existing compiled
caches, without compiling or executing a kernel for this review.

| Compiled layout | Artifact prefix | Implemented reduction |
| --- | --- | --- |
| Row-major input, two specializations | BVX3PBUO / RMTCDZC7 | Pair channels c/c+64, sequential eight adjacent pairs, XOR 4/2/1 |
| Aligned channel-major input | X35D3V56 | Pair c/c+64, then c/c+32, XOR 2/1 then 16/8/4 |
| Unaligned channel-major input | 4XTQHWYJ | Pair c/c+64, sequential sixteen stride-four pairs, XOR 2/1 |

The unrolled variants fuse the first squared deviation into the rounded second
square. The unaligned artifact retains its variance loop and fuses the second
square into the rounded first square. Explicit operations preserve these FMA
orders, the initial zero addition, `div.full.f32` division by 128,
`rsqrt.approx.ftz.f32`, FP32 mean, affine FMA and round-to-nearest BF16 stores.
The saved BF16 mean in the original kernel is not substituted for its FP32 mean.
The channel-major layout selection follows the original stride divisibility by
16. N128 exercises the aligned case; implementation of the other recovered
layouts does not constitute a runtime validation at N256/N257.

[build.py](build.py) pins C16/C17 sources, verifies the recovered evidence and C17
result, and reverses the norm-only replacement to prove that all remaining
header bytes match C16. It regenerates C17 taps from both original and patched
headers and requires identical output: run order and residual epilogue are
unchanged. The original, replacement and generated sources are archived in a
fresh receipt directory. Existing outputs are refused. Native source trees are
copied unchanged. The C17 relative-output compile-path issue is avoided by
resolving output and source paths before staging.

## Unchanged diagnostic

[compare_norm.py](compare_norm.py) imports the SHA-pinned C17 harness and replaces
only its private build-receipt validator. The original `run` function, observers,
model methods and all controls execute unchanged. No model monkeypatch or new
tensor cache is introduced.

The scope remains N128, actual blocks 0 and 47, independent outgoing/incoming
and their cumulative pair, all-one/asymmetric masks and original/changed/reset
panels: 12 cases, 36 panels, 72 required tapped-versus-untapped bitwise controls
and 336 ordered boundary records. Independent incoming uses the original input;
cumulative incoming includes outgoing error. The original saved C05 block47
replay and unchanged native48 replay retain their original labels. This does
not test a trained 48-layer C18 composition.

Every boundary reports strict errors, bitwise equality and differing BF16
values/bits. `first_nonbitwise` remains distinct from `first_strict_failure`.
The six caller-owned snapshot planes remain 24 MiB, are reused, and are copied
to CPU one panel at a time. No raw tensors are archived. Native and Torch
allocation guards, stable mirrors/scratch/generation, original BF16-reduction
setting, no VMM/short-pair path, no allocator retries/OOM, exclusive GPU process
and the 1 GiB headroom floor remain unchanged. There is no timing or trace claim.

Result schema is `nucleo_c18_triangle_norm_diagnostic_v1`; inherited `c16_*` and
`c17_*` resource keys identify the reused ABI. `status=completed`, exit 0 and
`diagnostic_controls_passed=true` mean the controlled diagnostic completed.
`equivalent` / `candidate_equivalent` independently report final numerical
equivalence and can remain false. A control or execution failure returns
`status=failed`, exit 1. Root decides any subsequent repair or expanded test.

## Commands

Build only after root authorization, with the pinned C16 toolchain environment.
Stage the unchanged C17 source/result and the complete recovered evidence tree
alongside C18, since validation requires them.

```sh
# cwd: plans/full-intron-folding/nucleo_native_path_20261216
CUDA_VISIBLE_DEVICES='' cycles/c03/.venv/bin/python cycles/c18/build.py \
  --output "$PWD/cycles/c18/build_receipts/attempt01"
```

`--verify-only` performs source/evidence/reversal checks without compilation or
staging. `--stage-only --output ABSOLUTE_NEW_PATH` additionally prepares an
isolated source bundle without compilation. `--native-source` and `--cpp-source`
can select the exact pinned local trees.

```sh
# cwd: study directory; inputs, environment and build receipt pinned by root
cycles/c03/.venv/bin/python cycles/c18/compare_norm.py \
  --library cycles/c18/build_receipts/BUILD/stack_stage.so \
  --build-receipt cycles/c18/build_receipts/BUILD/build.json \
  --build-sha256 FROZEN_BUILD_RECEIPT_SHA \
  --states cycles/c02/prepared/stack_states.pt \
  --weights cycles/c02/prepared/weights48 \
  --capture cycles/c01/prepared/capture.pt --tokens 128 --output NEW_OUTPUT
```
