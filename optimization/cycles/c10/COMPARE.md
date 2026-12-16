# C10 triangle temporary-lifetime comparison

`compare_memory.py` compares the original 48 distinct Pairformer blocks with
the same classes and FP32 checkpoint weights adapted by `TriangleMemory`.
The candidate's only math-body edits delete `ab`, `a`, and `b` after triangle
contraction, then delete `x` after output normalization. The adapter privately
clones the pinned six-function CuEq call chain. No parameter caching, graph,
mixed native stack, kernel replacement, or LayerNorm change is included.

The question is whether ending those temporary references earlier lowers live
tensor peak memory while preserving original outputs and execution behavior.
The C08 harness supplies pinned input, numerical, allocator, forward-identity,
and trace helpers; C10 never calls its parameter-cache implementation. See
[MEMORY.md](MEMORY.md) for the adapter contract.

## Matched protocol

Both arms retain all 48 genuine trained blocks and use the actual C01 BF16
capture cropped to 128 or 256 tokens. Settings remain FP32 parameters,
BF16 CUDA autocast, CuEq 0.9.1 multiplication and attention, TF32, eval/no-grad,
`pair_mask=None`, `inplace_safe=True`, and chunk size 256. Original fused
LayerNorm uses the legacy default stream. One outer warm autocast context spans
correctness, three warmup pairs, six alternating timing pairs, and a separate
trace. This preserves the matched AMP scope described in
[AMP_CACHE_SCOPE.md](../c03/AMP_CACHE_SCOPE.md).

Original / changed / original-again controls compare complete 48-block outputs.
Changed inputs are the captured values multiplied by 0.97 in FP32 and rounded
to BF16. Both arms must respond, and repeat controls must pass. The unchanged
parent strict limits are relative RMS <= 1e-4 and scaled maximum <= 1e-3;
bitwise equality is recorded separately. Non-finite outputs stop execution.
Finite numerical failures retain diagnostics and collect no timing data.

The harness checks the checkpoint/state/capture lineage, 48 distinct state
hashes, block0 identity, parent thresholds, original source hashes, exact
framework versions, and fused-LayerNorm binary. Each correctness invocation
must make 96 public CuEq multiplication and 96 attention calls without explicit
Torch fallback. Function-clone filenames and names preserve the C03 code-frame
observer. Candidate snapshot and original forward identities must remain
stable; the snapshot must report zero cached tensor bytes. Context exit must
restore the candidate instance methods.

## Memory and timing measurements

After both arms warm up, each of the 12 measured invocations independently
resets Torch peak-memory statistics immediately before timing. It records
allocated/reserved bytes before and after, absolute allocated/reserved peaks,
and each peak minus that invocation's starting value. Both models, both working
buffers, and the shared warm AMP cache remain resident. The harness requires
the same allocated/reserved starting baseline for every invocation and no newly
retained live tensors afterward. CPU copies from correctness are kept outside
timing; temporary GPU output references are released before warming.

`timing_memory.arms` gives per-arm medians; the paired median reduction in
`peak_extra_allocated_bytes` is reference minus candidate. Every raw per-arm
measurement remains under `timings[].memory`. This measures live Torch tensor
peak memory for each invocation against the same resident baseline. It does
not isolate a standalone model's total footprint. The allocator pool is never
flushed, so reserved memory can remain equal even when live allocation peaks
fall; neither reserved memory nor sampled free-device memory is a substitute
for the live allocation comparison. No positive memory or speed effect is a
pass condition.

Timing uses CUDA events and synchronized wall time. Resets from CPU captures
into resident GPU buffers, validation, statistics, and host output copies are
outside measured windows. The entire harness therefore includes transfers.
Device-allocation/free, segment, retry, and OOM counters must stay stable after
warmup; ordinary allocations from the existing Torch pool are allowed. NVML
samples every 50 ms, and synchronized boundaries require at least 1 GiB free
and no other compute process. This headroom evidence is sampled.

The separate two-arm trace requires kernels and rejects measured-window
host/device transfers, device allocation/free, VMM mapping, unified-memory,
and page-fault events. It supplements allocator and identity checks. Exit 0
requires numerical and residency checks; exit 2 retains `numerical_failure`
or `blocked`. Six pairs are a technical pilot. These cropped 48-block results
do not establish full-1434-token or full-model feasibility or throughput.

## Root-audited invocation

From `/home/jward` on Dell, with a new output directory:

```sh
study=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
source "$study/cycles/c01/toolchain/env.sh"
source "$study/cycles/c01/headers/env.sh"
export PYTHONPATH="$study/cycles/c01/nucleo_source"
export NUCLEO_KERNEL_CACHE="$study/cycles/c03/layernorm_cache"
PYTHONDONTWRITEBYTECODE=1 "$study/cycles/c03/.venv/bin/python" -B \
  "$study/cycles/c10/compare_memory.py" \
  --states "$study/cycles/c02/prepared/stack_states.pt" \
  --capture "$study/cycles/c01/prepared/capture.pt" --tokens 128 \
  --output "$study/cycles/c10/export_attempt01/n128_d48"
```

The second cell changes tokens/output to 256. Depth is fixed at 48. No
parameter-cache, graph, tolerance, or full-size override is provided.

## Preparation record

Prepared 2026-12-16 with local static checks only: Ruff, formatting, mypy,
syntax compilation, and AST comparisons. The operation, input-reset, and
barrier bodies are identical to frozen C08. Static checks also verified no
parameter-cache invocation and a peak reset before each arm's event window.
No Dell command or CPU/GPU runtime test was used for this preparation.

- C10 script SHA256: `0b1ed233ef2da7dae9d618109bb733fbf64c8fe75f5608297698c34ae3a6dca7`.
- C08 helper SHA256: `91bfaa3329e13eaa3e82eec59ddb8a31d63e997c03e88a13d9fba21c9982373a`.
- C03 support SHA256: `c63ceec1afb592922e7135aea69a3e616fe60cfe7c84e0e8a4cb6fc0fbafc916`.
- Fused LayerNorm SHA256: `425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a`.

The adapter's source hash and snapshot pins are recorded in `result.json` and
must also be frozen by the root dispatch audit. Local commands, working
directory `/Users/jward/code/geneweaver-protein-dna`:

```sh
.venv/bin/ruff check --no-cache plans/full-intron-folding/nucleo_native_path_20261216/cycles/c10/compare_memory.py
.venv/bin/ruff format --no-cache --check plans/full-intron-folding/nucleo_native_path_20261216/cycles/c10/compare_memory.py
.venv/bin/mypy --ignore-missing-imports --follow-imports=skip \
  --cache-dir /private/tmp/nucleo-c10-mypy \
  plans/full-intron-folding/nucleo_native_path_20261216/cycles/c10/compare_memory.py
```
