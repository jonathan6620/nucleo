# N1434 resident feasibility — CPU source review, 2026-12-16

**The current comparison harness is not ready for N1434 on 6 GiB.** Its base
FP32 buffers and two 48-block weight sets already exceed the 5 GiB payload budget
required to leave 1 GiB free. A smaller native mixed harness is plausible, but
the existing large-input paths violate the current unchanged-allocation-counter
gate. Strict FP32 also needs an explicit blocked-triangle policy and scratch
lifetime work. No full-size execution or performance result is claimed here.

Inputs are the actual [capture receipt](../../export/capture.json):
`s[1434,384]`, `z[1434,1434,128]`, both BF16, captured after the RNA template,
MSA and contact modules. The full `export/capture.pt` was SHA256-verified locally:
`f22f07e7b879679f2bf7d4ff8661854fbca139ea91231dcb34f61cde2f5d8b47`.
The [48-block export](../c02/prepared/weights48/stack.json) contains 147,400,704
FP32 parameters, 589,602,816 bytes. All quantities below use GiB = 2^30 bytes;
they are source allocation lower bounds or explicitly named branch inventories,
not an extrapolation of measured N128/256 peaks.

| Fixed resident object / harness inventory | GiB |
|---|---:|
| One FP32 pair, `1434² × 128 × 4` | 0.980547 |
| One BF16 pair | 0.490273 |
| One FP32 single, `1434 × 384 × 4` | 0.002051 |
| Native FP32 pair/sequence masks | 0.007666 |
| One complete 48-block FP32 weight set | 0.549110 |
| Mixed native FP16 weight mirror, additional to FP32 | 0.274555 |
| Current strict harness base: original, changed, reference, native; two weight sets | **5.036280** |
| Current strict validation: those four + two gold outputs + one cumulative clone | **7.984075** |

The harness inventories include matching single tensors and masks, but exclude
all operator scratch, CUDA/cuBLAS context, allocator reservation and derived
weights. The seven-pair point occurs in the changed-input cumulative comparison
while the two original gold outputs remain resident ([harness](stack_benchmark.py)).
The mixed weight mirror is compulsory: `halfGroup()` groups all slash-free
`block0...block47` keys together, and the first `Wh()` converts the whole group
([common.cuh:2472](build_receipts/20261216T151822Z/native_source/af3/src/common.cuh#L2472)).

## Path selection and actual scratch lifetimes

`SHORT_PAIR_TIMES=18` asks whether `18 × N² × 128 × 4 > room`, including for
mixed mode. Here the left side is **17.649845 GiB**. `room` is the first sampled
free memory plus held scratch, minus one twentieth of the card and any configured
fold cache reserve. Thus `shortPair` is necessarily true on an otherwise empty
6 GiB card; BF16 storage does not change this threshold
([common.cuh:1541–1597](build_receipts/20261216T151822Z/native_source/af3/src/common.cuh#L1541)).

| Native path at `C=128`, `np=ceil(N/8)×8=1440` | Named allocations / liveness |
|---|---|
| FP32 whole triangle | Three padded FP32 planes (`a,b,prod`), full FP32 `norm`, at least 256 MiB `pg`, then three 256 MiB output buffers remain allocated together: **4.946856 GiB scratch**. One working pair + one weight set + masks/single raises the lower bound to **6.486230 GiB**. |
| FP32 blocked triangle | Whole padded FP32 `b`; block `a,prod`; mask/LN/projection/output chunks. Initial width is 360 rows, optionally enlarged toward 1024. Scratch inventory is **1.796143 GiB at 360**, **2.708008 GiB at 1024**. All `trib.*` are released after each triangle. |
| Mixed fused whole triangle | BF16 `a,b,prod` and FP16 output gate, all padded: **1.977539 GiB**. The normalized input plane and projection/gate intermediate are not materialized. |
| Mixed fused blocked triangle | BF16 whole `b` plus block `a,prod,gate`: **0.865173 GiB at 360**, **1.549072 GiB at 1024**; allocation failure can shrink below 360. FP8 remains disabled. |
| FP32 pair transition | Chunked `x,wide,gated` at 65,536 rows: **0.406250 GiB**, retained. A whole request would be **12.747110 GiB** and cannot fit. |
| FP32 grid attention | `shortPair` omits full `grid.norm`, but retains a 256 MiB normalization chunk, whole 4-head raw/bias arrays, and row-chunk act/transposed-act/QKVG/gathered/output buffers. Initial 91 rows can grow to 256: **0.809452–1.712047 GiB** named scratch across both directions. |
| Mixed fused grid attention | At 256 rows, bias + raw16 + QKVG + gathered total **0.575698 GiB**. QKVG/gathered are released after each direction; bias/raw16 remain. |
| Single attention | Despite `shortPair`, its `min(N, CHUNK/(16N))` is still **1434**, so query chunking saves nothing at this size. Strict scratch includes a whole pair-sized LN buffer and four 16-head score arrays: **1.483129 GiB**; fused mixed omits LN/flat: **0.312575 GiB**. |

Allocation evidence: [triangle and blocked paths](build_receipts/20261216T151822Z/native_source/af3/src/pairtrack.cuh#L900),
[FP32 whole buffers](build_receipts/20261216T151822Z/native_source/af3/src/pairtrack.cuh#L1295),
[transition](build_receipts/20261216T151822Z/native_source/af3/src/pairtrack.cuh#L1463),
[grid](build_receipts/20261216T151822Z/native_source/af3/src/pairtrack.cuh#L1836),
[single track](build_receipts/20261216T151822Z/native_source/af3/src/trunk.cuh#L2327).
These exclude derived weight concatenations/tiles and library workspaces.
Mixed pair transition can stay on-chip through `fusedTransition`; the listed
mixed estimates assume that fitting Ada branch, not the unfused fallback.

**`shortPair=true` does not force a blocked triangle.** The whole-form lever asks
for `5 × np² × C × 2 = 2.471924 GiB` even when `T=float`. With a minimal FP32
harness this test can succeed although the actual whole FP32 allocation cannot
fit. It keeps only the default card eighth (0.75 GiB), not the requested 1 GiB.
Neither a larger `SHORT_PAIR_TIMES` nor setting it to zero fixes that decision.
An explicit existing `TIGHT_STACK`/blocked dispatch or corrected FP32 fit policy
would need a new adapter and validation; the current ABI exposes neither.

The [C03 wrapper](build_receipts/20261216T151822Z/stack_candidate.cu#L129) calls
stages directly. It does not enable `SHARED_FAMILIES` or invoke `pairUpdates`'
`releaseBetween` policy. Consequently retained `tri.*`, `grid.*`, `tr.*` and
`st.*` cannot simply be combined by taking their maximum. Source defaults leave
scratch sharing disabled. Even when all triangle buffers are released, other
families remain resident between blocks.

## Device-only options and remaining blockers

The smallest useful resettable native harness would hold one BF16 captured pair,
one working pair, two small FP32 singles, masks and one resident 48-block native
weight set. Generate the changed input into the same working buffer; keep gold
validation outputs on CPU outside measured calls, and evaluate reference/native
in separate processes so both weight sets and validation clones need not coexist.
Each implementation must still keep all its selected weights resident during its
own run. This is a new measurement protocol, not a change to the frozen pilot.

For strict FP32, that layout plus **forced 360-row blocked triangle and reuse of
dead stage scratch** has a **3.827842 GiB listed payload**, leaving 1.172158 GiB
below the 5 GiB budget for omitted costs. This is a design estimate, not a fit
guarantee: the current wrapper does not enforce either condition, and the full
reference implementation still needs independent memory validation.

For existing mixed fast, the same two-pair layout, full FP32+FP16 native weights,
four whole-triangle planes, retained single/transition scratch, and a 256-row grid
chunk totals **4.695127 GiB** before derived caches, context, fragmentation and
pool reservation. Only **0.304873 GiB** remains below the 5 GiB budget. It is a
plausible memory probe after scratch accounting, not ready for a fit claim.

Blocked contractions and row chunks are entirely on-device computations; they do
not imply host paging. However, `releaseScratch` synchronizes and updates release
and memory-generation counters; lean mixed grid releases every direction. Thus
these paths cannot pass the current unchanged-counter timing gate. A persistent
preallocated scratch scheme needs its own equivalence/residency validation.
`SCRATCH_DIRECT` remains false in this DSO. Upstream `pages::*` is device VMM
mapping, not evidence of host swapping; it is nevertheless excluded by this
study's no-VMM criterion. Upstream host-parking paths, such as the pre-MSA pair,
are separate and are not called by the stack wrapper. No paging or weight
offloading is proposed to make these estimates fit.

Finally, the export and ABI cover only Pairformer blocks. Nucleo-specific input
embedding, RNA/template/MSA/contact preparation, recycle orchestration, diffusion
conditioning/denoising/sampling, distogram/confidence heads and final structure
assembly have not been mapped and validated by this integration. Generic upstream
files with those module names do not establish a Nucleo port. Even a resident
48-block N1434 result would remain a stack result, not a complete fold.

Reproducibility: this review used immutable build `20261216T151822Z`, native
revision `65305ff4581d8ce48e159741ff84da24a31ff04d`. SHA256 of `common.cuh` is
`a0fb31ba1b8b68f63ba139ca4bc135a92f66895c8b0bcf535144a95fb6134b65`,
`pairtrack.cuh` is `3786ea9c6c3339ff19e73e9e67c789035cf734025a2ce639f546ec12adff85c3`,
and `trunk.cuh` is `cd5f3ecf428e36def1288db34153c273f413facd78f52f4ce407bc4a46d33437`.
Reproduce the byte inventories from `/Users/jward/code/geneweaver-protein-dna`:

```bash
.venv/bin/python -B plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/full_size_preflight.py
```

The helper verifies the full capture and three header hashes, reads the existing
48-block export receipt, and prints integer byte/GiB formulas to stdout. It does
not read native `model.bin`, write outputs, import Torch or call a GPU.
