# C15 causal original pair-stage substitutions

`compare_stages.py` tests the next two controls proposed in
[C12's source review](../c12/NEXT_NATIVE.md), using the immutable C05 library and
all 48 distinct checkpoint blocks. It changes host routing only. Each process
runs one named variant against the unchanged original BF16/CuEq stack:

| `--variant` | Operations in every block |
| --- | --- |
| `triangles_transition` | Original CuEq outgoing/incoming; native attention stages 2–3; original BF16 pair transition and residual; native single stage 5 |
| `original_pair` | Original complete pair track, stages 0–4; native single stage 5 |

The first variant tests whether restoring the earliest differing pair-stage
family prevents cumulative drift. Sufficiency is unknown. The second is a
decomposition control: the original pair track never reads single activations,
and native single reads pair without writing it. Its pair output must therefore
be **bitwise equal at every block**. Native single still uses FP16 internals and
FP32 residuals; this is not a complete original-math implementation.

The inherited mixed limits remain relative RMS `0.01` and scaled maximum `0.05`
for both outputs at every block. The exact-pair requirement adds a control for
`original_pair`; it does not relax those limits. Failed variants retain numerical
diagnostics and receive no speed timing. No C06 patch, C08 cache, C10 lifetime
adapter, graph, new native code, or fallback backend is used.

## Exact routing and provenance

The pinned C05 `diagnose_precision.reference` helper supplies the original
operations: `stop=2` gives outgoing/incoming; `stop=5` also gives both attentions,
their original transpose/contiguous boundaries, and transition/residual. Its
single argument is unused before stop 6. Passing the native FP32 single as an
unchanged placeholder therefore does not alter the original pair arithmetic.

CuEq triangle returns a new pair tensor. `original_pair_prefix` assigns that
returned tensor to `mixed['hybrid']['pair']` before any subsequent native call.
Native pointers are looked up from that current tensor at every invocation.
The pair remains contiguous BF16; single remains FP32 between blocks. The final
single copy into preallocated BF16 output is inside the timed operation.

Both variants use native fast1/tf321, selector0, `(mask_all_ones=1,
short_pair_times=18.0)`, resident FP32 all-one native masks, and explicit legacy
stream handle `1`. Original modules remain eval mode with FP32 leaf parameters,
original fused LayerNorm and CuEq0.9.1. One outer no-grad/BF16 AMP scope, with
cache enabled, spans correctness, warmup, timing and trace. No stage helper opens
another AMP context. Original attention chunk size is 256.

C15 imports pinned C12 utility functions for source/data checks, detailed errors,
saved snapshots and parameter metadata. It retains the C03/C05/C08 helper pins,
actual C01 capture, ordered 48 C02 state dictionaries/native prefixes and export
pins, original source pins, immutable C05 library/build/stage API, and C03
LayerNorm binary pin. All effective paths and hashes are written to `result.json`.
Frozen predecessor source files are not edited.

## Controls and acceptance

Before cumulative tests, the original helper receives saved C05 block-47
`original_prefix47.pt`. Its stop-2 or stop-5 result must bitwise match the
independently saved `stage2_incoming.pt['reference']` or
`stage5_pair_transition.pt['reference']`. Public CuEq call counts are checked.

The unchanged full-native ABI must replay saved C05 `native_full48.pt` exactly.
An all-native split `(0,2), (2,2), (4,1), (5,1)` in every block must then match
that full ABI bitwise, including raw FP32 single storage. The original first
full-stack panel must replay saved `original_full48.pt` exactly. The known
unchanged-native numerical failure is retained as a diagnostic, without timing
eligibility.

Original / changed / original-again inputs run all 48 blocks for reference,
unchanged native and candidate. Changed inputs use CPU FP32 multiplication by
0.97 followed by BF16 rounding. Every block records finite outputs, absolute
RMS, reference RMS, relative RMS, scaled maximum and exact equality. Reference
backend counts are two CuEq multiplications/two attentions per block. Candidate
counts are two multiplications and zero attentions for `triangles_transition`,
or two of each for `original_pair`. These are crop counts for N128/N256.

The result schema is `nucleo_c15_causal_pair_stages_v1`; `variant` and
`require_bitwise_pair` identify the intervention. The candidate keeps C12's
`hybrid` arm name. Every block has `candidate_backend` and
`candidate_gate_passed`; whole-stack gates also record the exact-pair condition.
Changed inputs must affect every arm; the original-again endpoint must exactly
reproduce each arm. The actual whole-stack functions used for timing must match
their cumulative endpoints bitwise. Numerical failure is recorded separately
from blocked identity/backend/routing/resource controls.

Only a passing variant proceeds to three warmup pairs and six alternating
reference/candidate timing pairs, recording CUDA-event and synchronized wall
duration, raw pairs and paired median speedup. Input resets, CPU gold copies and
error calculation are outside timing. The complete harness includes transfers;
the measured operations must be resident.

The unchanged 1 GiB floor uses NVML sampling plus synchronized CUDA free-memory
checks and exclusive compute PID. Native scratch/generation/releases/VMM token
must remain fixed after full-native warmup; VMM and short-pair fallbacks are
forbidden. Torch retry/OOM counts start at zero and remain zero; device allocator
and segment counters must stay stable after warmup. Original parameter/method
identities are checked throughout. Separate two-arm tracing retains neither
shapes nor profiler memory records and rejects transfers, allocation/free, VMM,
unified-memory and page-fault events in measured annotations. The saved
per-invocation allocator peaks are diagnostics, not isolated-arm memory claims.

## CLI and local preparation

Required arguments: `--library PATH --weights DIR --states PATH --capture PATH
--tokens {128,256} --variant {triangles_transition,original_pair} --output NEW_DIR`.
Depth is fixed at 48; no tolerance, stage or backend override is exposed. Four
separate cells cover two variants at two crop sizes, so one failed variant does
not hide another variant's numerical result.

Only through the root's serial audit/dispatcher, from `/home/jward` on Dell:

```sh
study=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
source "$study/cycles/c01/toolchain/env.sh"
source "$study/cycles/c01/headers/env.sh"
export PYTHONPATH="$study/cycles/c01/nucleo_source"
export NUCLEO_KERNEL_CACHE="$study/cycles/c03/layernorm_cache"
PYTHONDONTWRITEBYTECODE=1 "$study/cycles/c03/.venv/bin/python" -B \
  "$study/cycles/c15/compare_stages.py" \
  --library "$study/cycles/c05/stack_stage.so" \
  --weights "$study/cycles/c02/prepared/weights48" \
  --states "$study/cycles/c02/prepared/stack_states.pt" \
  --capture "$study/cycles/c01/prepared/capture.pt" --tokens 128 \
  --variant triangles_transition \
  --output "$study/cycles/c15/export_attempt01/n128_triangles_transition"
```

Exit 0 means `passed`; exit 2 retains `numerical_failure` or `blocked` evidence.
These are cropped stack diagnostics, not full-model throughput or full-1434-token
feasibility claims. Preparation on 2026-12-16 used local static checks only;
there was no Torch import, Dell process, build or GPU execution by this agent.

Local working directory `/Users/jward/code/geneweaver-protein-dna`:

```sh
.venv/bin/ruff check --no-cache plans/full-intron-folding/nucleo_native_path_20261216/cycles/c15/compare_stages.py
.venv/bin/ruff format --no-cache --check plans/full-intron-folding/nucleo_native_path_20261216/cycles/c15/compare_stages.py
.venv/bin/mypy --ignore-missing-imports --follow-imports=skip \
  --cache-dir /private/tmp/nucleo-c15-mypy \
  plans/full-intron-folding/nucleo_native_path_20261216/cycles/c15/compare_stages.py
```
