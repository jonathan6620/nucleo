# C11 full-size memory admission

Predeclared on 2026-12-16 before full-size execution: C11 uses a **512 MiB hard
free-memory floor** plus a **256 MiB allowance for unmodelled allocations**.
This replaces the preceding 1 GiB resource reserve for C11 only. Numerical limits
remain relative RMS ≤1e-4 and scaled maximum error ≤1e-3, with bitwise equality
reported separately. Failed admission or execution stops the comparison; neither
the floor nor allowance may be lowered for a retry. OOM/retry-based exploration,
host paging, C08 caches, and graphs are outside this protocol.

The question is whether the original BF16/CuEq stack and C10 both execute the
actual 1,434-token input within this resident-memory policy, with equivalent
outputs, and whether C10 reduces measured peak memory. C10 already passed all
48 distinct layers and original/changed/original panels bitwise at N128/N256,
but whole-stack crop peak memory was unchanged and speed was neutral
([closed C10 result](../c10/research_results_20261216.json)). Full-size memory
benefit remains unmeasured.

## Inputs and matched caller

Use one resident set of 48 original FP32 parameter dictionaries from
`../c02/prepared/stack_states.pt`, SHA256
`ad543521edce1f83cd689d99eecaf8bffb9b39f101cc909dadad4776b4dc4693`.
The full capture is `../../export/capture.pt`, SHA256
`f22f07e7b879679f2bf7d4ff8661854fbca139ea91231dcb34f61cde2f5d8b47`.
Its keys include `s`, `z`, and `state_dict`; the latter matches trained block 0.
The captured BF16 shapes are `[1434,384]` and `[1434,1434,128]`, at the first
main Pairformer block, cycle 0, after RNA template/MSA/contact modules
([capture metadata](../../export/capture.json)). This is a stack-boundary test,
not a complete fold.

Preserve eval/no-grad, FP32 parameters with their original `requires_grad`, one
outer BF16 autocast context, TF32 enabled, legacy default stream, CuEq triangles,
`pair_mask=None`, `chunk_size=256`, and `inplace_safe=True`. Call the original
`block(...)` interface in both arms. Install/restore `TriangleMemory` on the same
instances outside each candidate invocation; verify restoration and parameter
identity. Do not change module-call semantics to obtain a smaller estimate.

Capture, changed inputs, and gold outputs remain on CPU. Changed input is the
existing `(value.float() * 0.97).to(torch.bfloat16)` transformation on CPU.
Create each GPU reset outside timing and **pop/consume it from its input holder**
when execution begins. Keep only the loop's current single/pair values. Copy
outputs to CPU in BF16 before metric conversion, then drop every GPU output alias
before the next reset. A persistent GPU input dictionary would retain another
full pair plane through later blocks and invalidate the inventory below.

## Source inventory and usable hardware capacity

GiB denotes 2^30 bytes. At N1434:

| Quantity | Bytes |
| --- | ---: |
| One BF16 pair plane, `P = 1434² × 128 × 2` | 526,427,136 |
| One BF16 single representation, `S = 1434 × 384 × 2` | 1,101,312 |
| Temporary BF16 pair mask, `M = 1434² × 2` | 4,112,712 |
| Actual 48-block FP32 parameters | 589,602,816 |
| Original eligible Linear BF16 AMP casts, source estimate | 259,756,032 |
| Fixed allocation allowance, `U` | 268,435,456 |
| Fixed free-memory floor, `H` | 536,870,912 |

Pinned CuEq `_tri_mul_update`, lines381–419, retains normalization `P`, gated
projections `2P`, contraction `P`, normalized contraction `P`, and final output
`P`: `6P` internal overlap. C10's two deletions reduce its internal maximum to
`4P`. Include the current triangle input and the block argument retained by
ordinary module calls: `8P` original versus `6P` candidate. These are visible
tensor inventories, not exact device peaks; the fixed allowance covers small
temporaries and potential allocator/workspace overhead. Source pins and the
exact intervention are in [C10 MEMORY.md](../c10/MEMORY.md).

Competing stages have smaller source-visible inventories at this size:

- `utils.chunk_layer` lines723–749 preserves the triangle bias's singleton batch;
  `biases[1].float()` is `[1,4,1434,1434]`, **32,901,696 bytes**, without a
  256-fold expansion. A chunk Q/K/V plane is
  `Q = 256 × 1434 × 128 × 2 = 93,978,624` bytes. Three full residual/normalized
  planes plus eight chunk-sized buffers (including the previous output chunk),
  bias copies, masks and softmax statistics total roughly **2.27 GiB** before
  resident weights. This follows `TriangleAttention._chunk`, the original
  attention wrapper, and CuEq's contiguous Q/K/V/output allocations.
- Eval `Transition.forward`, `primitives.py` lines208–240, chooses **eight
  chunks** for 2,056,356 flattened rows. The largest has 257,045 rows. Full
  residual/output liveness plus chunk normalization and two widened projections
  is about `3P + 9 × 257045 × 128 × 2 = 2.0224 GiB`, before resident weights.

These bounds explain why the unchanged crop peak does not settle N1434
feasibility: attention chunks span the whole row batch at the crops, but only
256 rows here. They do not replace the full-size peak/admission measurements.

The saved RTX4050 Laptop receipt reports **6,055,591,936 usable bytes
(5.639709 GiB)**, rather than 6 GiB
([hardware receipt](../c03/export_production_attempt01/n128_d1/result.json)).
The original visible payload including weights/estimated AMP casts is about
4.718071 GiB; C10 is about 3.737524 GiB. Prior C08 receipts imply about
147,587,072 bytes outside Torch reserved memory, using saved total minus sampled
minimum free minus peak reserved; this is a planning proxy, not a simultaneous
measurement. With that proxy, the original admission margin is only
**36,708,536 bytes (35.01 MiB)**. Fresh free-memory measurements decide admission.

## Admission and shallow pilot

Warm all 48 blocks at N128 inside the same outer autocast context. Drop all crop
GPU activations, synchronize, and clear inactive allocator cache outside any
measurement; weights and AMP casts remain resident. Record allocated/reserved
bytes, actual free/total CUDA memory, device/process state, and counters. Before
uploading any N1434 activation require:

| Arm | Required free CUDA memory after resident-weight warmup |
| --- | ---: |
| Original: `8P + S + M + U + H` | **5,021,937,480 bytes (4.677044 GiB)** |
| C10: `6P + S + M + U + H` | **3,969,083,208 bytes (3.696497 GiB)** |

Do not add the weights/AMP estimates again: their actual residency already
reduces measured free memory. Do not credit an inactive pool twice. Measure at
the defined activation-free boundary after its cleanup; recheck admission for
each matched memory epoch.

First execute **N1434 depth 2, actual blocks 0/1**, with all 48 weights and AMP
casts resident. Run original/changed/original for both arms. Use separate memory
epochs, dropping all activations and clearing inactive allocator cache between
arms while keeping parameters and the outer AMP context alive. Report warm
allocation peaks and warmed counter-stable execution separately. Record peak
allocated/reserved memory, the minimum sampled free memory, synchronized boundary
free memory, parameter/method invariants, and allocator counters. Sampling is
not continuous proof of the minimum; retained pool peaks and the allowance
provide additional evidence. No pool flush, host transfer, or extra host
synchronization belongs inside timed stack execution.

At N1434, triangle attention splits into six 256-row chunks per direction.
The backend audit must therefore observe `12 × depth` public CuEq attention
calls (24 at depth2, 576 at depth48), alongside `2 × depth` multiplicative
updates (4/96). The crop expectation of two attention calls per layer does not
apply to the full-size caller.

Both arms must pass admission, strict output/reset controls, measured headroom,
zero OOM/retry increments, and exclusive compute-process checks before extending
to 48 layers. After warmup, device allocation/free counters must remain stable. Any
failure is recorded and stops expansion. If the original cannot fit, do not
claim full-size parity or a paired speed advantage from candidate-only execution.

## Full48 comparison and runtime bound

The full stage uses six correctness forwards (three panels × two arms), two
warmup forwards, and six balanced technical timing pairs: **20 full-stack
core passes**. Two separate trace passes, one per arm, are also required before
accepting a full-size speed result: **22 passes total**. Disable profiler shape
and memory recording to avoid retaining tensor references, and apply the same
numerical/resource gates. If the deadline prevents those traces, the result is
incomplete or blocked; tracing cannot be silently omitted to accept speed.
Reset/copy/CPU metrics and C10 installation/restoration are outside
timing. Reset peak statistics separately for each arm. A common warmed allocator
pool may retain the original arm's larger reservation, so distinguish allocated
peak differences from isolated-epoch residency measurements.

Latest saved original C10 full48 medians are 0.205170 s at N128 and 0.954256 s at
N256. Quadratic/cubic planning scenarios imply roughly 30–168 s per N1434 pass,
or 10–56 min for 20 passes. This is a budget range, not a measured prediction.
The actual full-size pilot determines the expansion budget:

`1.25 × 20 × 24 × t2 + 120 ≤ 3600 seconds`,

where `t2` is the slower arm's warmed two-layer execution duration in seconds,
excluding reset/copy/metrics and first-use compilation. The declared 25% margin
covers the two additional trace passes and execution overhead. Predeclare a 300 s shallow
pilot limit and 3600 s full-stage limit. Do not reduce correctness controls or
timing rounds after observing a budget failure. No full-size speed result is
accepted without both arms' numerical and resident controls.

This note is a pre-execution design. It was prepared locally without Dell or
GPU commands; the separately owned harness implements and records these gates.
