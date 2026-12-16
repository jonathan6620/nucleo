# Native execution cycle 01 — Dell RTX4050

Parallel implementation of a fixed-buffer CUDA graph runtime and native resident block batching, followed by serial matched test cells. This cycle uses 128/256-token crops of the verified CP110109.1 +1A seed101 first Pairformer activation, depths 1/2, and FP32 with TF32 disabled. Depth 2 repeats the same trained first block: it is an execution test, not validation of distinct trained stack weights.

Five arms share input, weights, GPU and library: original fused-LayerNorm Nucleo, native eager calls, native batched call, graphed eager calls, and graphed batched call. Original Nucleo stays on the legacy default CUDA stream. Native graphs use explicit streams and retained buffers. Inputs are checked in original/changed/original order. Numerical equivalence precedes 16 interleaved timing rounds. Graph setup, input copies and profiler work are outside those timings.

The Dell has 6 GiB VRAM. Require 1 GiB headroom, no native short-pair fallback or competing compute job, fixed native scratch and separate transfer/allocation diagnostics. Profiler driver-event coverage is reported; an absent event is not proof that an unobserved API was unused. Full 1434-token and production BF16 measurements remain outside this cycle.

## Files

- `graph_runtime.py`, `GRAPH.md`: graph lifetime and stream contract.
- `stack_stage.cu`, `export_stack.py`, `STACK.md`: repeated/native stack execution and exact mapping.
- `toolchain.json`, `BUILD.md`, `build.json`, `compile.sh`: isolated pinned Dell build.
- `prepared/receipt.json`: original capture and prepared data hashes.
- `manifest.json`: frozen code, inputs, four cells and deadlines.
- `cycle_driver.py`: one lock, pause check, serial cells, immutable attempts and terminal hashes.
- `export_attempt01/`: per-cell results/logs, traces and terminal archive.
- `research_plan.v1.json`, `review.v1.json`, `run.v1.json`: audited dispatch.

## Recorded commands and recovery

From `/Users/jward/code/geneweaver-protein-dna` (2026-12-16):

```sh
uv run --frozen --no-sync python scripts/research_audit.py check plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/review.v1.json --stage pilot
uv run --frozen --no-sync python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/review.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/run.v1.json
```

The dispatcher uses SSH alias `dell-xps`, the same relative study directory under `/home/jward/code/geneweaver-protein-dna`, and its isolated `.venv`. It sources `toolchain/env.sh`, sets `PYTHONPATH` to pinned `nucleo_source`, then uses `uv run --frozen --no-sync`. Each cell has 240 s and the external controller timeout is 1800 s. No cloud resources, timers or automatic resubmissions are created. Place `PAUSED` in remote C01 to stop subsequent dispatches. Do not kill other jobs or shut down the laptop.

On failure, retain the attempt and log, diagnose its cause, then create a versioned manifest/review and a new output directory for only missing or invalid cells. Reuse successful output. The driver checks all frozen hashes before GPU work. The dispatcher recovers outputs with resumable checksum rsync. Verify terminal names, sizes and hashes locally before claiming completion.

## Completed first cycle — 16 December 2026

All four configurations passed the original fused-LayerNorm comparison and changed-input graph replay checks. The maximum relative RMS error was 3.92e-7. The native path was 1.48–1.77× faster than original Nucleo in these cropped FP32 block tests. Batching and graph replay added no consistent gain over native eager execution; their median ratios were 0.969–1.008. Neither is promoted as a speed optimization.

| Tokens | Repeated depth | Original ms | Native ms | Paired native speedup | Batch/native | Graph/native | Combined/native |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 1 | 17.83 | 11.96 | 1.483× | 1.004× | 1.008× | 1.005× |
| 128 | 2 | 35.98 | 23.45 | 1.550× | 0.990× | 0.987× | 0.998× |
| 256 | 1 | 107.32 | 60.84 | 1.765× | 0.995× | 1.004× | 0.996× |
| 256 | 2 | 203.25 | 114.92 | 1.688× | 0.998× | 0.992× | 0.969× |

Ratios above 1 mean faster. Each ratio is the median of 16 interleaved paired rounds; absolute times are medians, so their quotient can differ. These are technical repeats on one laptop. Depth 2 repeats one trained first block; it does not validate distinct trained layers. Graph setup cost was 96–551 ms and is reported separately.

The tests retained 3.27–4.87 GiB free memory, fixed native allocation/release counters, inactive native VMM, no allocation retries/OOMs or short-pair fallback, and no observed measured host transfers/allocations. Driver trace coverage is incomplete at 256 tokens; the source-level guards and allocator diagnostics supplement it. GPU compute processes were absent after completion. No cloud resource was created.

Attempt 01 stopped before measurements because Python development headers were missing. Exact matching headers repaired the original reference; its source and kernels were unchanged. Both attempts are retained, with 60/60 archived files verified. Both research audits are closed.

Results: [research_results_20261216.json](research_results_20261216.json), [assessment.json](assessment.json), and [export_attempt02](export_attempt02). Next use the measured kernel profile to select fusion work, then validate distinct trained blocks and production BF16/full-size folds. Existing reports remain unchanged.

## Measured bottleneck

In the separate 256-token/depth-2 native profiler pass, 98 kernels consumed 138.691 ms across a 138.826 ms GPU span (99.90%). FP32 attention accounted for 48.19% and SGEMMs for 37.50% of kernel time. This supports the lack of extra graph speedup in this cycle. Candidate next work is FP32 attention parallelization and fusing pair-transition widening/SwiGLU or triangle projection/gating. Current region cost is not a predicted saving.

Reproduce the diagnostic from the repository root:

```sh
uv run --frozen --no-sync python plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/profile_summary.py
```

Input: `export_attempt02/n256_d2/trace.json`; output: [profile_summary.json](profile_summary.json). This profiled pass is slower than the unprofiled 114.923 ms median; use the interleaved timing results above for speed comparisons.
