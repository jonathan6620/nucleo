# C08 original-math parameter-cache comparison

`compare_original.py` compares the unmodified original 48 genuine Pairformer
blocks with a second set of the same classes and FP32 checkpoint parameters.
Only the candidate instances receive `ParameterCache` adapters. There is no
native mixed-precision stack, graph capture, or LayerNorm stream/source change.
Preparation and checks used CPU work only; the root audit owns serial GPU runs.

## Matched execution

Both arms use the real BF16 single/pair capture, original FP32 parameters,
CuEquivariance 0.9.1 multiplication and attention, TF32, eval/no-grad,
`pair_mask=None`, `inplace_safe=True`, chunk size 256, and the unchanged original
fused LayerNorm on the legacy default stream. Each arm has all 48 distinct
trained blocks resident. Parameters are constructed, loaded, and moved before
guard contexts; their normal version counters and autocast eligibility remain.

One outer CUDA BF16 autocast context with `cache_enabled=True` spans numerical
controls, both-arm warmups, all six timing pairs, and the separate trace. Thus
both arms retain eligible AMP weight casts, matching later recycles within one
original prediction. [AMP_CACHE_SCOPE.md](../c03/AMP_CACHE_SCOPE.md) records the
caller/source evidence and the earlier per-invocation scope distinction.

The candidate caches only original FP32 triangle projection/gate concatenations
and the original LayerNorm affine BF16/FP32 dtype conversions. Preparation runs
outside timing using original operations. CuEq internal casts and activation
operations remain unchanged; the candidate does not cache activations or replace
parameters with a blanket BF16 model copy. See [PARAMETER_CACHE.md](PARAMETER_CACHE.md)
for the cache module's exact scope and invalidation contract.

## Correctness and resource gates

Original / changed / original-again controls compare final full-stack single and
pair outputs. Changed inputs multiply the actual capture by 0.97 in FP32 and
round to BF16. Both arms must respond to that change. Repeat controls and each
candidate/reference comparison must pass the parent `tolerances.strict` limits:
relative RMS <= 1e-4 and scaled maximum <= 1e-3. Bitwise equality is recorded
separately. Non-finite values stop execution; finite tolerance failures retain
their measurements and collect no speed timings.

The C02 ordered state-file SHA, all 48 distinct canonical states, exact C01
capture SHA, capture/block0 identity, parent tolerance manifest, original source
hashes, framework versions and fused-LayerNorm binary are checked. The receipt
also records the parameter-cache module SHA. A Python call observer requires
96 CuEq multiplication and 96 attention calls for each full-stack arm and rejects
explicit Torch fallback. It observes code frames, so cloning triangle globals
does not bypass the observer by retaining an unwrapped function reference.

The cache is explicitly prepared once. Its metadata validation and complete
snapshot (generation, keys, pointers, signatures and bytes) must remain stable
outside every measured operation. Original module instance/class forward
identities must remain unchanged. On successful context exit, candidate methods
must return to their original bindings.

NVML samples free memory and compute PIDs every 50 ms; synchronized boundaries
also check CUDA memory. Every observation requires at least 1 GiB free and no
other compute process. This is sampled evidence, not continuous allocation proof.
After three warmup pairs, Torch device-allocation/free and segment counters,
allocation retries and OOM counters must remain unchanged during timing and
trace. Ordinary tensor allocations from Torch's existing pool are allowed.

## Timing and trace scope

Six alternating reference/candidate pairs record CUDA-event and synchronized
wall time. Input resets copy from CPU capture tensors into resident GPU working
buffers **outside** timing and trace windows. Cache validation, pointer checks,
numerical reductions, and host bookkeeping also occur outside timing. The
claim of residency applies to measured operations; the complete harness does
perform input/output transfers.

The separate trace contains two `cycle_measured_*` annotations. Each includes
its final CUDA synchronization so GPU kernels fall within the recorded window.
The audit requires kernel activity and rejects host/device transfers, device
allocation/free, VMM mapping, unified-memory or page-fault events in those
windows. Torch allocator and cache metadata checks supplement trace visibility.
No graph is attempted; a later graph comparison needs the separate stream fix
and audit.

`result.json` records all controls, exact-equality flags, raw timings, paired
median ratio, cache snapshots, allocator counters, sampled headroom, trace audit,
and source/data pins. Exit 0 / `passed` requires every numerical and residency
gate; exit 2 retains `numerical_failure` or `blocked`. Six pairs are a technical
pilot. These are cropped 48-block results, not full-model throughput estimates.

## Audited commands

From `/home/jward` on Dell, after the root audit, use a new output directory:

```sh
study=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
source "$study/cycles/c01/toolchain/env.sh"
source "$study/cycles/c01/headers/env.sh"
export PYTHONPATH="$study/cycles/c01/nucleo_source"
export NUCLEO_KERNEL_CACHE="$study/cycles/c03/layernorm_cache"
PYTHONDONTWRITEBYTECODE=1 "$study/cycles/c03/.venv/bin/python" -B \
  "$study/cycles/c08/compare_original.py" \
  --states "$study/cycles/c02/prepared/stack_states.pt" \
  --capture "$study/cycles/c01/prepared/capture.pt" --tokens 128 \
  --output "$study/cycles/c08/export_attempt01/n128_d48"
```

The second cell changes tokens/output to 256. All runs use 48 layers, and a
separate trace is always collected after passing the numerical gate. No library,
native-weight export, depth override, graph option, or tolerance override is used.

## Preparation checks and pins

Ruff and mypy passed. A GPU-hidden C03 CPU check verified real input hashes and
all 48 original states, strict RMS/maximum threshold boundaries, exact equality,
non-finite rejection, candidate-instance forward-token isolation/restoration, and
positive/negative trace controls. It confirmed that transfers outside measured
windows are allowed while transfers or allocation inside them fail the audit.
CUDA remained uninitialized. Actual GPU parity and performance remain untested
by this preparation.

- Comparison script: `91bfaa3329e13eaa3e82eec59ddb8a31d63e997c03e88a13d9fba21c9982373a`.
- Reused C03 support: `c63ceec1afb592922e7135aea69a3e616fe60cfe7c84e0e8a4cb6fc0fbafc916`.
- Original fused LayerNorm: `425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a`.

Local checks from `/Users/jward/code/geneweaver-protein-dna`:

```sh
.venv/bin/ruff check plans/full-intron-folding/nucleo_native_path_20261216/cycles/c08/compare_original.py
.venv/bin/mypy --ignore-missing-imports --follow-imports=skip \
  --cache-dir /private/tmp/nucleo-c08-mypy \
  plans/full-intron-folding/nucleo_native_path_20261216/cycles/c08/compare_original.py
```
