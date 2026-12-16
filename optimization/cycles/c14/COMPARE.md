# C14 full-size comparison with C13 weight storage

C14 stages a fresh full-size comparison after C13 exact crop validation. Both
arms share **one resident set of 48 genuine blocks with C13 weight storage**:
only the three single-transition linear weights per block are BF16; all other
parameters remain FP32. `reference` calls the original Pairformer forwards;
`triangle_memory` adds only the frozen C10 lifetime adapter. These labels and
their storage policy are explicit in `arm_labels`. This is not a comparison
against an all-FP32 parameter-residency baseline.

The implementation derives from immutable [C11 compare_full_size.py](../c11/compare_full_size.py),
SHA256 `c29bad0e6a8f793549b5c869a44ed106fd200a175e45f30578ff468fe793151b`.
Changes are limited to C13 proof admission, CPU weight preparation and validation,
and corresponding provenance/labels. C11's activation ownership, resource
thresholds, numerical controls, memory epochs, timing, trace and runtime policy
remain unchanged. The failed C11 result remains intact.

## Mandatory prior evidence

The CLI requires the C13 manifest and both N128/N256 result paths, each with an
explicit SHA256 pin supplied by the root audit. Before CUDA initialization, the
manifest's source pins and strict/resource/timing policy are verified; each result must
match its supplied hash, final C13 harness hash, frozen preparation helper,
actual 48-state/checkpoint provenance, strict limits, and exact whitelist.
Both must have completed successfully with all three full-stack panels bitwise
equal, passing original-again and changed-input controls, all 144 selected CUDA
weights equal to original GPU BF16 casts, all unselected weights unchanged,
six timing pairs, passing separate trace, zero retry/OOM counters, no other GPU
compute PID, and at least the original 1 GiB crop headroom.

Pins:

| Component | SHA256 |
| --- | --- |
| C13 `compare_weights.py` | `7a5c474c80a3e1401b6bdc64c614a7ecc0ab24d93fb55aabfa8c0f92a9c4595b` |
| C13 `prepare_weights.py` | `4cffb30df5fda282fed057258f91b9690a6cb23ef4c2ccd4895a1060fafa066f` |
| C10 `triangle_memory.py` | `6c9c8268a09f628c66dc5868ef79f05fca66a8ad86ee5950e1c569f862aeac0e` |

No result hash is inferred from a passing flag or generated at launch. Missing,
failed, incomplete or mismatched evidence blocks execution. C14 depth48 also
requires its own passing depth2 pilot with identical C13 evidence, inputs,
helper hashes, arm labels and policies.

## Preparation and unchanged full-size protocol

The immutable FP32 CPU checkpoint stays loaded for the entire process. Each
original block loads its distinct state on CPU; the pinned C13 helper then
converts the exact whitelist before **any** block moves to CUDA or enters AMP.
A separate CPU comparison checks every prepared parameter against the retained
state, using BF16 casts only for the whitelist. Original forwards are checked
unchanged. After CUDA placement, dtype/pointer/version metadata is frozen and
validated outside each arm; C10 installs/restores only within its invocation.
Original CPU checkpoint hashes are rechecked before success. No CPU or GPU
second model, persistent GPU reset source, or GPU gold output is retained.

The resulting parameter payload is **419,733,504 bytes**, including 169,869,312
BF16 bytes and 249,864,192 FP32 bytes. Expected parameter-plus-AMP reduction is
324 MiB, as derived in [C13 WEIGHTS.md](../c13/WEIGHTS.md). This is logical payload,
not a measured free-memory guarantee; allocator slack and workspaces remain
subject to the original admission and observed guards.

The actual BF16 N1434 capture remains
`f22f07e7b879679f2bf7d4ff8661854fbca139ea91231dcb34f61cde2f5d8b47`.
All 48 prepared blocks warm at N128 in one outer BF16 CUDA autocast context with
cache enabled. After crop activations are released and only inactive allocator
storage is cleared, measured free memory must satisfy **both** original rules:

| Arm | Fixed required free bytes |
| --- | ---: |
| Original forwards: `8P + S + M + 256 MiB + 512 MiB` | 5,021,937,480 |
| C10 lifetime: `6P + S + M + 256 MiB + 512 MiB` | 3,969,083,208 |

Here `P=526,427,136`, `S=1,101,312`, and `M=4,112,712` bytes. Resident weights and
AMP casts are already reflected in measured free memory. No floor/allowance
reduction, OOM probing, paging or VMM admission bypass is permitted.

The [C11 protocol](../c11/COMPARE.md) and [source memory inventory](../c11/MEMORY.md)
otherwise apply unchanged: CPU original/changed/original-again inputs and gold;
fresh GPU upload outside timing; popped input holder; original `block(...)`
calls with eval/no-grad, BF16 autocast, TF32, CuEq0.9.1, default stream, unchanged
fused LayerNorm, `pair_mask=None`, `inplace_safe=True`, and chunk size 256. Outputs
are copied to CPU and deleted outside timing; allocated bytes must return to
the resident baseline. Strict relative RMS <=1e-4 and scaled max <=1e-3 remain.

Depth 2 requires CuEq multiplication/attention counts 4/24; depth 48 requires 96/576.
Numerical panels precede isolated candidate→reference warm/peak epochs. Six
alternating timing pairs then retain stable device allocation/free counters,
with two mandatory separate trace passes rejecting transfers, allocations,
VMM and paging in measured windows. NVML and synchronized boundaries enforce
the fixed 512 MiB floor and exclusive compute PID. No C08 cache, graph or native
kernel intervention is composed.

Pilot limit 300 seconds and full-stage limit 3,600 seconds include preparation.
Expansion requires `1.25 * 20 * 24 * t2 + 120 <= 3600`, with `t2` the slower
warmed depth 2 median synchronized wall duration; its maximum is 5.8 seconds.
The 20 core forwards and 2 additional trace passes are mandatory. The root serial
dispatcher must impose the same hard process timeouts; any failure stops the
stage, with no reduced controls or candidate-only speed claim.

## Invocation and local verification

Through the root audit/serial dispatcher only, using the unchanged C03 Python,
C01 toolchain/source environment and C03 LayerNorm cache. The root supplies the
six C13 evidence variables below from its frozen manifest:

```sh
study=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
PYTHONDONTWRITEBYTECODE=1 "$study/cycles/c03/.venv/bin/python" -B \
  "$study/cycles/c14/compare_full_size.py" \
  --states "$study/cycles/c02/prepared/stack_states.pt" \
  --capture "$study/cycles/c01/capture.full.pt" --depth 2 \
  --c13-manifest "$c13_manifest" --c13-manifest-sha256 "$c13_manifest_sha256" \
  --c13-n128-result "$c13_n128_result" --c13-n128-sha256 "$c13_n128_sha256" \
  --c13-n256-result "$c13_n256_result" --c13-n256-sha256 "$c13_n256_sha256" \
  --output "$study/cycles/c14/export_attempt01/n1434_d2"
```

Depth 48 uses the same evidence arguments, a new output directory, and
`--pilot-result "$study/cycles/c14/export_attempt01/n1434_d2/result.json"`.
Existing output directories are rejected. Exit 0 means passed; exit 2 preserves
the blocked/numerical-failure receipt. A passed pilot can remain ineligible for
expansion. This measures the captured Pairformer boundary, not a complete fold.

Prepared locally 2026-12-16. Working directory
`/Users/jward/code/geneweaver-protein-dna`:

```sh
.venv/bin/ruff check --no-cache plans/full-intron-folding/nucleo_native_path_20261216/cycles/c14/compare_full_size.py
.venv/bin/ruff format --no-cache --check plans/full-intron-folding/nucleo_native_path_20261216/cycles/c14/compare_full_size.py
.venv/bin/mypy --ignore-missing-imports --follow-imports=skip \
  --cache-dir /private/tmp/nucleo-c14-mypy \
  plans/full-intron-folding/nucleo_native_path_20261216/cycles/c14/compare_full_size.py
```

Bounded source/AST checks verify unchanged C11 operation/invocation/admission,
runtime arithmetic and controls; CPU preparation precedes every `.cuda()`.
The proof gate was exercised locally against both recovered C13 results and
their frozen manifest; it accepted them and rejected an incorrect explicit
result hash. Independent read-only source review found no integration blocker.
No Dell command, Torch runtime test or GPU execution was performed during staging.
