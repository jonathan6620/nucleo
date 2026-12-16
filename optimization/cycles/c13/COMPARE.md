# C13 selective-weight crop comparison

`compare_weights.py` compares two original 48-block Pairformer stacks on the
actual N128 and N256 BF16 captures. Only the candidate's three
`single_transition.linear_no_bias_{a,b}.weight` / `linear_no_bias.weight`
parameters per block are stored as BF16, using [prepare_weights.py](prepare_weights.py).
All other parameters remain FP32. The original model, forwards, activation and
residual boundaries, chunking, LayerNorm and CuEq 0.9.1 backends stay unchanged.
This comparison uses no C08 parameter adapter, C10 lifetime adapter, graph or
native implementation. [WEIGHTS.md](WEIGHTS.md) documents the source review and
inference-only conversion contract.

## Fixed controls

Both arms load the same 48 distinct ordered C02 checkpoint states. Conversion
occurs on the candidate's CPU modules before model CUDA placement or autocast.
Independent harness checks require every original CPU parameter to equal its
checkpoint value, every unselected candidate parameter to remain exact FP32,
and exactly 144 selected candidate parameters to equal CPU BF16 conversions.
After placement, every selected tensor must equal the **GPU BF16 cast** of the
corresponding original FP32 tensor; all unselected GPU tensors must remain exact.
These checks precede warm autocast and measurement.

| Stored parameter payload across 48 blocks | Reference | Candidate |
| --- | ---: | ---: |
| Selected weights, bytes | 339,738,624 | 169,869,312 |
| All parameters, bytes | 589,602,816 | 419,733,504 |

Parameter identities, pointers, versions, dtype/shape/layout, forward methods
and eval mode are checked around later work. The helper's runtime validator
requires CUDA BF16 autocast with caching and the original `no_grad` policy.
Parameters are constructed and moved outside `inference_mode`.

Original / changed / original-again panels run all 48 blocks for both arms.
Changed inputs use the established CPU FP32 multiply by 0.97 followed by BF16
rounding. Both final single and pair outputs must be finite, satisfy unchanged
strict limits (relative RMS ≤ `1e-4`, scaled maximum ≤ `1e-3`), **and be bitwise
equal between arms**. Repeat panels must also be bitwise equal to their first
panel; changed inputs must affect both arms. Backend audits require 96 CuEq
triangle-multiplication and 96 attention calls per arm, with no explicit fallback.

## Timing and memory interpretation

One outer BF16 autocast scope with its ordinary AMP cache enabled spans all
controls, three paired warmups, six alternating timing pairs and a separate
trace. Both arms use original fused LayerNorm on the legacy default stream.
Resets, weight validation, CPU output copies and metrics are outside measured
windows. Warmup, timing and trace discard operation outputs consistently.
Failed strict or bitwise controls collect no speed timings.

The inherited **1 GiB** free-memory floor, exclusive compute-process guard and
unchanged allocator policy apply. After warmup, allocator device allocation/free
and segment counters, current allocated/requested/reserved/active bytes, and
parameter tokens must remain stable. Retry/OOM counters start at zero and cannot
increase. The separate trace rejects measured-window host transfers, device
allocation/free, VMM mapping, unified memory and page-fault events; driver-event
visibility is reported explicitly.

`result.json` records stored parameter totals, memory before warm AMP,
allocated/requested statistics after each released correctness/warmup output,
the joint after-warm state, and each invocation's peak increments. Both models
and their AMP caches are resident together. Their shared peaks or sequential
warmup changes **do not measure a standalone live-memory saving**. The 162 MiB
stored-parameter reduction is exact payload accounting; the helper's additional
AMP-mirror estimate remains logical accounting until a fresh-process full-size
admission measures actual memory. Crop parity alone does not authorize a speed
claim or establish full-size feasibility.

## Root-controlled command

Prepared 2026-12-16. Only the root's serial audited dispatcher runs this command;
there was no Dell CPU/GPU execution during preparation. Working directory on
Dell: `/home/jward`.

```sh
study=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
source "$study/cycles/c01/toolchain/env.sh"
source "$study/cycles/c01/headers/env.sh"
export PYTHONPATH="$study/cycles/c01/nucleo_source"
export NUCLEO_KERNEL_CACHE="$study/cycles/c03/layernorm_cache"
unset CUEQ_TRITON_TUNING
PYTHONDONTWRITEBYTECODE=1 "$study/cycles/c03/.venv/bin/python" -B \
  "$study/cycles/c13/compare_weights.py" \
  --states "$study/cycles/c02/prepared/stack_states.pt" \
  --capture "$study/cycles/c01/prepared/capture.pt" --tokens 128 \
  --output "$study/cycles/c13/export_attempt01/n128_d48"
```

The second cell changes tokens/output to 256. Depth is fixed at 48; there is no
dtype, threshold, graph or composition override. Exit 0 means every required
control passed. Exit 2 retains a `numerical_failure` or `blocked` result. A
full-size redo waits for both crop cases and a separate root admission review.

Pinned preparation SHA256:
`4cffb30df5fda282fed057258f91b9690a6cb23ef4c2ccd4895a1060fafa066f`.
The harness also pins C03 support, C08 comparison/residency helpers, original
model source files, the original LayerNorm binary, checkpoint states, capture
and strict-threshold manifest. Helpers are reused without invoking their adapters.

Local checks use the existing frozen repository environment, from
`/Users/jward/code/geneweaver-protein-dna`:

```sh
UV_CACHE_DIR=/private/tmp/nucleo-c13-uv-cache uv run --frozen --no-sync \
  python -m ruff check --no-cache \
  plans/full-intron-folding/nucleo_native_path_20261216/cycles/c13/compare_weights.py
UV_CACHE_DIR=/private/tmp/nucleo-c13-uv-cache uv run --frozen --no-sync \
  python -m ruff format --no-cache --check \
  plans/full-intron-folding/nucleo_native_path_20261216/cycles/c13/compare_weights.py
UV_CACHE_DIR=/private/tmp/nucleo-c13-uv-cache uv run --frozen --no-sync \
  python -m mypy --follow-imports=skip --cache-dir /private/tmp/nucleo-c13-mypy \
  plans/full-intron-folding/nucleo_native_path_20261216/cycles/c13/compare_weights.py
```

Static checks and source/byte-inventory validation cannot establish CUDA cast
equality, numerical parity, residency or performance; those remain runtime gates.
