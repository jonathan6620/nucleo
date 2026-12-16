# C07 memory proposal — stopped before implementation

2026-12-16: root reported that C06 failed both actual 48-layer production-parity
cases (pair relative RMS approximately 1.77%/1.86%, versus the unchanged 1% gate),
and instructed this task to stop. The C05 baseline also failed production parity.
**No C07 build, source patch, compilation, harness or GPU run was created.**
Memory work remains blocked on production numerics; these notes do not promote
either arithmetic implementation.

The inspected source is the immutable C06 receipt
`../c06/build_receipts/20261216T155708Z/native_source/af3/src`. Its three rounding
patches were read without modification. Under the existing Dell Ada conditions
(sm89, approximately 100 KiB shared memory per SM), the intended N1434 paths are:

- Whole BF16 triangle: `triangle<half>` selects the wide BF16 contraction, then
  `triangleOutRun<128,4,BF16>` selects the C06-patched `triangleOutK` epilogue.
  The small-set family requires sm80; tensor-core-specific alternatives do not
  apply to sm89. This assumes the whole-triangle memory lever succeeds.
- Lean grid with 91 rows: each chunk uses `gridOut128` → `gridOutRaw` → the
  C06-patched `gridOutK`. `persist` defaults to false, and chunking prevents the
  whole-pair small-set shortcut. The sm89 hardware excludes the other shortcuts.
- Pair transition: its large-row branch selects `MT=1` because the two-tile form
  needs 59,392 bytes and the source chooses one tile when per-SM memory is below
  `2 × (59,392 + 1,024) = 120,832` bytes. This reaches C06's patched epilogue.
  The single track remains outside those three rounding interventions.

Source coverage of these stores does not establish numerical correctness. C06's
failed whole-stack results are the controlling evidence.

For N1434, C128, padded N1440 and 48 actual native blocks, the proposed inventory
with **two BF16 pair buffers**, FP32 singles/masks, no reference weights, no
sharing and retained named scratch is:

| Named resident payload | Bytes | GiB |
|---|---:|---:|
| Two BF16 pairs | 1,052,854,272 | 0.980547 |
| FP32 native weights plus compulsory FP16 mirror | 884,404,224 | 0.823666 |
| Four padded whole-triangle BF16/FP16 planes | 2,123,366,400 | 1.977539 |
| Fused mixed grid scratch, row cap 91 | 315,289,856 | 0.293637 |
| Mixed single-attention scratch | 335,624,832 | 0.312575 |
| Single-transition scratch | 14,317,056 | 0.013334 |
| Two FP32 singles and native masks | 12,636,408 | 0.011769 |
| **Total listed payload** | **4,738,493,048** | **4.413066** |

This leaves only 0.586934 GiB below a 5 GiB payload budget on a 6 GiB card with
1 GiB headroom. Derived weight tiles/concatenations, CUDA/cuBLAS context,
workspaces, allocator reservation and fragmentation are omitted. This is an
integer source-allocation inventory, not a measured peak or a fit guarantee.

The contemplated changes were limited to opt-in suppression of both
`releaseScratch` overloads, a final fused-grid row cap, and sealing after all
prefixes warm. A sealed call would need to reject new/growing scratch requests
before allocation, plus shape/precision/stream changes. Whole-triangle admission
would still need verification; `TIGHT_STACK`, `trib.` sharing, custom arenas,
host paging and VMM were excluded. Cropped controls would explicitly increase
`SHORT_PAIR_TIMES` to force lean-grid execution. None of those
changes was implemented after the numerical failure.

Arithmetic was checked locally using Python integers: pair `1434²×128×2`, padded
plane `1440²×128×2`, grid `1434²×16×4 + 4×1434×1440×2 +
(91×1434+128)×4×128×2 + 91×1434×128×2`; existing C02 export receipts supply
589,602,816 bytes of FP32 weights. No Torch import or GPU operation was used.
