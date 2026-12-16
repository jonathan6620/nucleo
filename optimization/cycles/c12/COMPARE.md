# C12 original pair-transition hybrid

`compare_hybrid.py` tests one intervention in every genuine Pairformer block:
keep C05 native stages 0–3 and 5, and replace stage 4 with the untouched original
BF16 pair transition followed by its BF16 residual addition. The original and
native 48-block weight sets remain resident. No C06 arithmetic patch, C08 cache,
C10 lifetime adapter, or graph is used.

[PRECISION.md](PRECISION.md) records the source boundaries and diagnostic
rationale. Native triangles, attention, normalization, and single-track
arithmetic still differ from the original BF16 implementation. Native single
residuals remain FP32 between blocks. This is a mixed-arithmetic hybrid, not an
identical-BF16 implementation. The existing parent `tolerances.fast` limits stay
relative RMS <= 0.01 and scaled maximum <= 0.05.

## Fixed boundary and inputs

Every block, including block 47, executes:

```python
native_stack_run_stages(..., block_index, 0, 4, 1, 1, 1)
pair.add_(blocks[block_index].pair_transition(pair))
native_stack_run_stages(..., block_index, 5, 1, 1, 1, 1)
```

The pair pointer remains contiguous BF16. The unchanged eval-mode transition
uses its original eight chunks at N128/N256, fused LayerNorm, BF16 projections,
activation/product boundaries, output buffer, and BF16 in-place residual add.
The original FP32 parameters are retained. Native single storage remains FP32;
its copy into a preallocated BF16 output is part of measured execution.

The explicit native stream argument is legacy handle `1`, matching Torch's
legacy default stream and unchanged fused LayerNorm. The native compilation's
per-thread default means an implicit stream pointer must not replace that
handle. C05 selector0, fast1/tf321, configuration `(1,18.0)`, and FP32 all-one
pair/sequence masks are unchanged.

The harness pins the C05 library
`2501fee346a67b6860a6d4bc60397491174155370005a37b56886f88cd97d8b8`,
its stage header/build receipt, C03/C05/C08 helpers, original source files,
transition source, environment versions, and original fused-LayerNorm binary.
It verifies the actual C01 BF16 capture, all 48 distinct C02 state dictionaries,
the corresponding consecutive native prefixes, and both native export files.

## Diagnostic controls before timing

The isolated transition control uses the pinned C05 block 47
`stage4_attention2.pt["reference"]` input and independent
`stage5_pair_transition.pt["reference"]` gold. Applying the hybrid's original
transition and residual to that identical input must reproduce the gold bitwise.
Native stage4 is also evaluated on the same original post-attention input and
its discrepancy is retained as a local arithmetic diagnostic.

The unchanged native full 48-block ABI must reproduce saved `native_full48.pt` bitwise.
Then all 48 blocks run split as native `(0,4)`, `(4,1)`, `(5,1)`; both final BF16
outputs and the raw FP32 single tensor must exactly match the unchanged full ABI.
This checks the proposed stage partition before replacing its transition.
The first current original full 48-block panel must also exactly replay saved
`original_full48.pt`. The saved native numerical failure remains visible.

Original / changed / original-again panels run all 48 genuine blocks for original,
native control, and hybrid. Changed inputs use the existing CPU FP32 multiply by
0.97 followed by BF16 rounding. Every block records native and hybrid cumulative
errors against the same original prefix, including absolute RMS, reference RMS,
relative RMS, scaled maximum, and exact equality. Original per-block backend
checks require two public CuEq multiplications and two attention calls with no
explicit Torch fallback at these crop sizes.

All hybrid cumulative comparisons and repeat controls must pass the unchanged
mixed limits; every output must be finite and every arm must respond to changed
inputs. Native errors against the original are diagnostic and do not authorize
native speed measurements. The exact whole-stack functions used for timing must
reproduce their cumulative diagnostic endpoints bitwise and pass comparison to
the original endpoint. Failed numerical gates retain the data and collect no
timings. An isolated bitwise or routing/replay failure is a blocked control.

## Matched timing and residency

One outer BF16 autocast context with `cache_enabled=True` and `torch.no_grad()`
spans all controls, warmups, timing, and trace. Both arms use TF32 and unchanged
original parameters; the reference uses original BF16/CuEq0.9.1 modules throughout.
All blocks are constructed, loaded, and moved before the no-grad/autocast guard.
Parameter metadata and original instance/class forward identities must stay
unchanged.

After the gates, three warmup pairs precede six alternating original/hybrid
timing pairs. CUDA-event and synchronized wall durations include final native
single conversion. CPU-to-GPU resets, CPU gold copies, errors, identity checks,
and receipt writing are outside measured windows. The complete harness includes
transfers; measured operations must be resident. Per-invocation Torch peaks are
recorded without changing allocator policy.

The original **1 GiB** free-memory floor applies to C12. NVML samples every 50 ms,
and synchronized boundaries also check CUDA free memory and exclusive compute
PID. No native short-pair fallback or VMM path is allowed. After the initial
full-native warmup, `(scratch_bytes, generation, releases, vmm_inactive)` must
remain fixed. Initial Torch retry/OOM counts must be zero and never increase;
device allocation/free and segment counters must remain stable after warmup.

The separate two-arm trace retains neither shapes nor profiler memory records.
It includes final synchronization in each measured annotation, requires kernels,
and rejects measured-window transfers, device allocation/free, VMM mapping,
unified-memory, and page-fault events. Native counters supplement Torch's view.
Sampling and tracing remain bounded evidence, not continuous proof of every
allocation. Accepted timing requires both numerical and residency checks.

## Root-audited command

CLI: `--library PATH --weights DIR --states PATH --capture PATH
--tokens {128,256} --output NEW_DIR`. Depth is fixed at 48. The immutable C05
snapshot directories are selected from the token count; there is no threshold,
depth, stage, cache, or graph override.

From `/home/jward` on Dell, only through the root's serial audit/dispatcher:

```sh
study=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
source "$study/cycles/c01/toolchain/env.sh"
source "$study/cycles/c01/headers/env.sh"
export PYTHONPATH="$study/cycles/c01/nucleo_source"
export NUCLEO_KERNEL_CACHE="$study/cycles/c03/layernorm_cache"
PYTHONDONTWRITEBYTECODE=1 "$study/cycles/c03/.venv/bin/python" -B \
  "$study/cycles/c12/compare_hybrid.py" \
  --library "$study/cycles/c05/stack_stage.so" \
  --weights "$study/cycles/c02/prepared/weights48" \
  --states "$study/cycles/c02/prepared/stack_states.pt" \
  --capture "$study/cycles/c01/prepared/capture.pt" --tokens 128 \
  --output "$study/cycles/c12/export_attempt01/n128_d48"
```

The second cell changes tokens/output to 256. `result.json` preserves all source,
snapshot and data pins; isolated and routing controls; native failure; 48-block
panels; whole-stack gates; raw timings/paired medians; counters/headroom; and the
trace audit. Exit 0 is `passed`; exit 2 retains `numerical_failure` or `blocked`.
These cropped technical pilots do not establish full-model throughput or
full-1434-token feasibility.

## Local preparation

Prepared 2026-12-16 without Dell commands, Torch imports, or GPU execution.
Local Ruff/format/mypy and syntax checks passed. Pure local AST/dispatch checks
verified all 48 hybrid stage sequences, original in-place transition without a
recast, native fast1/tf321/legacy-stream1 arguments, one outer autocast context,
unchanged mixed thresholds, and absence of cache adapters. All helper, library,
build, and saved-snapshot pins were checked locally. An independent source review
confirmed stage boundaries and required exact saved-baseline replay controls.

Local working directory `/Users/jward/code/geneweaver-protein-dna`:

```sh
.venv/bin/ruff check --no-cache plans/full-intron-folding/nucleo_native_path_20261216/cycles/c12/compare_hybrid.py
.venv/bin/ruff format --no-cache --check plans/full-intron-folding/nucleo_native_path_20261216/cycles/c12/compare_hybrid.py
.venv/bin/mypy --ignore-missing-imports --follow-imports=skip \
  --cache-dir /private/tmp/nucleo-c12-mypy \
  plans/full-intron-folding/nucleo_native_path_20261216/cycles/c12/compare_hybrid.py
```
