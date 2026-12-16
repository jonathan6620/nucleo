# C04 actual 48-block comparison

Prepared 2026-12-16; this script has not executed on a GPU during preparation.
`stack_compare.py` extends the C04 attention comparison to the actual 48 distinct
trained blocks at N256. It imports C03 `stack_benchmark_v2` for provenance,
dynamic-prefix native ownership, error reporting and residency helpers, and C04
`evaluate` for metrics and trace auditing. Those helper files must be staged
unchanged and included in the root dispatch manifest.

The three arms are original sequential `PairformerBlock.forward`, native baseline
flag 0, and C04 attention flag 1. Both native arms use one DSO, one loaded weight
set and the same prepared workspaces. Initialization uses flag 0, followed once
by `native_attention_prepare(256,4,256,legacy_stream=1)` before any flag 1 call.
Every native measured stack is one `native_stack_run(first=0,count=48)` call.

All tensors/parameters are FP32, with TF32, autocast and FP8 disabled. Original
calls retain fused LayerNorm, `pair_mask=None`, `inplace_safe=True`, torch triangle
multiplication/attention and chunk size 256. The full trained state artifact,
captured block0 equality, all 48 canonical state hashes, native export ordering,
mapping pins and native binary file hashes are verified using the C03 protocol.

Whole-stack controls use original input, both inputs scaled by 0.97, then original
input again. Baseline and candidate must each match original within relative RMS
`1e-4` and scaled maximum error `1e-3`; candidate must match baseline within
`1e-6` and `1e-5`. Both output tensors must respond to the changed inputs, and
restoring input must reproduce each arm within `1e-6`/`1e-5`. Per-layer controls
are not repeated here. Any numerical failure prevents timing; tolerances are fixed.

After three full-stack warmups per arm, **six technical rounds** run all six
permutations of the three arms once. Thus each arm occupies each position twice
and receives six samples. Weight loading, preparation, input reset/synchronization
and selector changes are outside both GPU-event and wall timing. Paired ratios
are baseline/candidate, original/baseline and original/candidate; values above 1
favor the denominator. Samples, medians and all six ratios are retained.

Resident guards require no other compute PID, at least 1 GiB sampled free memory,
no native short-pair/VMM path, stable native allocation/release/scratch counters,
unchanged reference parameter addresses and zero Torch allocator retry/OOM changes
during measurements. All used weights stay resident; memory failures are explicit.
A separate post-timing trace contains one measured window per arm and receives
the existing C04 transfer/allocation/VMM audit plus the same counter checks.
Driver visibility and sampled headroom retain the limitations of the pilot.

Root owns audited serial GPU dispatch. From the Dell repository root, with the
existing C01 toolchain/header environment and C03 fused-LayerNorm cache settings:

```bash
study=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
"$study/cycles/c03/.venv/bin/python" -B "$study/cycles/c04/stack_compare.py" \
  --library "$study/cycles/c04/build_receipts/20261216T153154Z/stack_stage.so" \
  --weights "$study/cycles/c02/prepared/weights48" \
  --states "$study/cycles/c02/prepared/stack_states.pt" \
  --capture "$study/cycles/c01/prepared/capture.pt" \
  --tokens 256 --depth 48 \
  --output "$study/cycles/c04/stack_attempt01/n256_d48"
```

The output directory must be new. `started.json`, append-only `progress.jsonl`,
final `result.json` and `trace.json` stay within it. Success uses
`equivalent=true,status="completed"`, compatible with the existing controller.
Process termination without a final receipt is failure. This remains a cropped
Pairformer-stack comparison, not full-size folding or deployed BF16 performance.

Local static checks, from `/Users/jward/code/geneweaver-protein-dna`:

```bash
.venv/bin/ruff check --no-cache plans/full-intron-folding/nucleo_native_path_20261216/cycles/c04/stack_compare.py
.venv/bin/ruff format --no-cache --check plans/full-intron-folding/nucleo_native_path_20261216/cycles/c04/stack_compare.py
.venv/bin/mypy --ignore-missing-imports --follow-imports=skip --cache-dir /private/tmp/nucleo-c04-stack-mypy plans/full-intron-folding/nucleo_native_path_20261216/cycles/c04/stack_compare.py
```
