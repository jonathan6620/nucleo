# C11 compact full-size comparison

`compare_full_size.py` compares original BF16/CuEq execution with the frozen C10
triangle-lifetime adapter on the actual 1,434-token capture. It keeps **one**
resident set of all 48 distinct FP32 blocks and one outer BF16 autocast context.
Depth 2 is the admission pilot; depth 48 requires its passing result and the
fixed runtime expansion rule. C08 parameter caching and graphs are absent.

[MEMORY.md](MEMORY.md) owns the predeclared source inventory and resource policy.
C11 changes the resource floor to 512 MiB and adds a 256 MiB unmodelled-allocation
allowance. It preserves the strict relative RMS <= 1e-4 and scaled maximum
<= 1e-3 limits. Neither memory constant can be lowered after a failure.

## Exact execution and admission

The input is `../../export/capture.pt`, SHA256
`f22f07e7b879679f2bf7d4ff8661854fbca139ea91231dcb34f61cde2f5d8b47`:
BF16 single `[1434,384]` and pair `[1434,1434,128]`. The original 57 block0
tensors must match the first of the 48 distinct C02 states. No padding or
synthetic full-size activation is used.

All 48 blocks warm at N128 under the same outer autocast context used throughout
the run. The harness drops crop GPU activations, synchronizes, and clears only
inactive allocator storage. The same FP32 parameters and eligible AMP casts
remain resident. At this activation-free boundary, and again before every
independent full-size memory epoch, actual free CUDA memory must satisfy both:

| Arm | Required free bytes |
| --- | ---: |
| Original: `8P + S + M + 256 MiB + 512 MiB` | 5,021,937,480 |
| C10: `6P + S + M + 256 MiB + 512 MiB` | 3,969,083,208 |

Weights and AMP casts are already included in measured used memory; they are
not added again. A failed paired admission ends the process before that epoch's
full-size upload. No OOM probing, lower-floor retry, or candidate-only speed
claim is produced.

Capture, changed inputs, and gold outputs stay on CPU. Each upload creates a
fresh mutable GPU input holder outside timing. `operation()` pops both tensors
from it and keeps only current single/pair values while calling the same
original `block(...)` interface. GPU outputs are copied to CPU in BF16 where
needed, then deleted before the next upload. Allocated bytes must return to the
resident baseline after release. There is no persistent GPU reset source or gold.

Both arms preserve eval/no-grad, original FP32 leaf parameters, BF16 autocast,
TF32, CuEq 0.9.1, legacy default stream, unchanged fused LayerNorm,
`pair_mask=None`, `inplace_safe=True`, and chunk size 256. `TriangleMemory` is
installed on the same instances only around each candidate invocation and
restored outside timing. Parameter identity/version metadata, original method
bindings, and the adapter's within-invocation snapshot must remain stable.

## Controls, memory epochs, timing, and trace

Original / changed / original-again panels compare the complete requested
prefix in both arms. Changed CPU inputs use the existing FP32 multiplication
by 0.97 followed by BF16 rounding. Both arms must respond, repeat outputs must
pass, and all outputs must be finite. Strict errors and bitwise equality are
recorded separately. Numerical failure retains diagnostics without speed timing.

Each correctness invocation starts a clean memory epoch. Public CuEq call
counts must be `2 * depth` for multiplication and
`2 * depth * ceil(1434/256)` for attention: respectively 4/24 at depth 2 and
96/576 at depth 48. Explicit Torch fallback is rejected. The chunk-aware count
is the full-size difference from the smaller crop harness.

After the numerical gate, two independent warm/peak epochs run candidate then
reference, clearing inactive storage and rechecking admission between them.
The last reference epoch leaves its larger warmed pool. Six alternating timing
pairs then run without pool flushing. Initial retry/OOM counters must be zero;
none may increase. Device allocation/free and segment counters must remain
unchanged through each timed reset, operation, and separate trace. CPU input
uploads and output copies remain outside measured operation windows.

Peak statistics reset independently for every invocation. `warm_epochs` gives
isolated-epoch peaks. Each `timings[].memory` records resident allocated/reserved
bytes, allocated output bytes, absolute allocated/reserved peaks, peak allocated
minus resident allocated bytes, and allocated bytes after output release.
`timing_memory.arms` gives the main per-arm medians. These measurements distinguish
live tensor peaks from a retained allocator pool; no positive memory or speed
effect is required for numerical/residency acceptance.

NVML samples every 50 ms and synchronized boundaries check the fixed 512 MiB
floor and exclusive compute PID. The receipt explicitly labels sampling limits.
Two **additional**, mandatory trace passes follow the 20 core forwards. Both
`record_shapes` and `profile_memory` are false to avoid profiler tensor-reference
retention. The existing pinned trace audit requires kernel activity and rejects
measured-window transfers, device allocation/free, VMM mapping, unified-memory,
and page-fault events. No accepted speed result omits those passes.

## Depth expansion and bounded invocation

CLI: `--states PATH --capture PATH --depth {2,48} --output NEW_DIR`, with
`--pilot-result PATH` required for depth 48 and rejected for depth 2. Tokens are
fixed at 1434. Depth 2 still keeps all 48 weights and warmed AMP casts resident.

The depth-48 process verifies that the pilot passed the same harness, helper
pins, inputs, strict limits, resource policy, admissions, headroom, controls,
12 timing samples, and trace. Its runtime rule is
`1.25 * 20 * 24 * t2 + 120 <= 3600`, where `t2` is the slower arm's warmed
depth-2 median synchronized wall duration in seconds. Thus the maximum `t2`
is 5.8 seconds. The 25% margin also covers the two extra trace passes; this is
a predeclared projection, not a measured full-stack duration.

The harness checks a 300-second pilot deadline or 3,600-second full-stage
deadline at synchronized boundaries and before success. The root dispatcher
must also enforce those hard process timeouts, since a Python boundary check
cannot interrupt a CUDA call in progress. It must stop expansion on any failure;
it may not reduce the controls, rounds, floor, or allowance to obtain a pass.

From `/home/jward` on Dell, only through the root audit and serial dispatcher:

```sh
study=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
source "$study/cycles/c01/toolchain/env.sh"
source "$study/cycles/c01/headers/env.sh"
export PYTHONPATH="$study/cycles/c01/nucleo_source"
export NUCLEO_KERNEL_CACHE="$study/cycles/c03/layernorm_cache"
PYTHONDONTWRITEBYTECODE=1 "$study/cycles/c03/.venv/bin/python" -B \
  "$study/cycles/c11/compare_full_size.py" \
  --states "$study/cycles/c02/prepared/stack_states.pt" \
  --capture "$study/export/capture.pt" --depth 2 \
  --output "$study/cycles/c11/export_attempt01/n1434_d2"
```

The separately admitted full cell uses `--depth 48`, a new output directory,
and `--pilot-result "$study/cycles/c11/export_attempt01/n1434_d2/result.json"`.
`result.json` preserves the source/input hashes, all admission decisions, controls,
warm peaks, paired timings, memory/counter evidence, and trace audit. Exit 0 is
`passed`; exit 2 retains a blocked or numerical-failure result. A passing pilot
can still have `expansion.eligible=false` because of the runtime budget. This is
a Pairformer-boundary comparison, not a complete-fold benchmark.

## Local preparation

Prepared 2026-12-16 with local static checks only. Ruff, formatting, mypy, syntax
compilation, exact original block-call AST comparison, holder-pop/output-release
checks, exact byte arithmetic, chunk-count checks, and runtime-boundary checks
passed. No Torch import, Dell command, CPU runtime model execution, or GPU work
was used to prepare the harness.

The script pins C08 comparison helpers (`91bfaa3329e13eaa3e82eec59ddb8a31d63e997c03e88a13d9fba21c9982373a`),
C03 support (`c63ceec1afb592922e7135aea69a3e616fe60cfe7c84e0e8a4cb6fc0fbafc916`),
and C10 adapter (`6c9c8268a09f628c66dc5868ef79f05fca66a8ad86ee5950e1c569f862aeac0e`).
The original fused LayerNorm remains
`425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a`.
The root source audit pins this new script and documents before dispatch.

Local working directory `/Users/jward/code/geneweaver-protein-dna`:

```sh
.venv/bin/ruff check --no-cache plans/full-intron-folding/nucleo_native_path_20261216/cycles/c11/compare_full_size.py
.venv/bin/ruff format --no-cache --check plans/full-intron-folding/nucleo_native_path_20261216/cycles/c11/compare_full_size.py
.venv/bin/mypy --ignore-missing-imports --follow-imports=skip \
  --cache-dir /private/tmp/nucleo-c11-mypy \
  plans/full-intron-folding/nucleo_native_path_20261216/cycles/c11/compare_full_size.py
```
