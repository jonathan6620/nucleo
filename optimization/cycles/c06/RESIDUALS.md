# C06: materialize BF16 updates before pair residual additions

C06 tests whether restoring the original model's outer BF16 update boundary
reduces accumulated mixed-precision pair drift. It changes exactly three
observed native kernel epilogues in a separate DSO. Numerical benefit and
runtime cost are unmeasured: no CUDA compilation or GPU execution was performed
while preparing these files. Root controls execution after the C05 diagnostics
and the new study audit.

## The intervention

Let `B(x)` mean round-to-nearest-even BF16 conversion and `F(x)` its exact
widening back to FP32. The BF16 residual is read into FP32 as `z`. The tested
boundary is:

```text
update = complete native FP32 output update
rounded_update = F(B(update))
new_pair = B(z + rounded_update)
```

The conversion is explicit CUDA `__float2bfloat16_rn`, followed by
`__bfloat162float`. CUDA documents the narrowing operation as
[round-to-nearest-even](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-math-api/cuda_math_api/group__CUDA__MATH____BFLOAT16__MISC.html).
The existing `pairSt4<PT>` performs the final residual BF16 store. Every
insertion is guarded by `if constexpr (std::is_same_v<PT, __nv_bfloat16>)`.
No FP16 conversion is added. The original float and half residual expressions
remain in their original branch or outside a discarded compile-time branch.

| Observed kernel | Original source site | Complete update rounded by C06 |
| --- | --- | --- |
| `triangleOutK` | `fused256.cuh:544` | The output projection, including any existing output bias, multiplied by the existing `sigmH` gate. |
| `gridOutK` | `fusedtriangle.cuh:1469` | The complete FP32 output-projection accumulator, after any existing output bias. |
| `fusedTransitionK`, `MT==1` | `fusedtransition.cuh:278` | The complete FP32 output-projection accumulator, after its existing optional bias branch. |

For triangle multiplication, the projection and gate are evaluated before the
BF16 cast. Neither the projection alone nor the gate alone is rounded by this
patch. `sigmH`, its arguments, and the product expression are retained. The
new explicit materialization prevents contracting that product with the
residual addition across the BF16 boundary. The non-BF16 branch keeps the
original multiply-add expression verbatim.

These three kernels occur in the saved C03 production traces at
[N128/depth1](../c03/export_production_attempt01/n128_d1/trace.json) and
[N256/depth2](../c03/export_production_attempt01/n256_d2/trace.json). Their
counts correspond to two triangle multiplications, two attentions and one
pair transition per block. This is evidence for the selected kernel paths at
those shapes; future measurements must verify which kernels actually execute.

The original Nucleo path materializes an update before the residual addition:
CuEq multiplication returns its BF16 output before `_kernel_out.add_(z)`;
triangle attention returns its output projection before `z += update`;
pair transition returns a BF16 output buffer before `z += update`.
C06 restores this one outer boundary. FP16 operands/weight caches, LayerNorm
reductions, approximate gates and other internal rounding differences remain
part of the native mixed path. It is not a complete BF16 arithmetic match.

The [N128 full-stack result](../c03/export_production_attempt01/n128_d48/result.json)
shows pair relative RMS error rising from 0.007424 at block 46 to 0.017074 at
block 47 while reference pair RMS falls from 109.137 to 42.382. Maximum
absolute error stays 56, and derived absolute RMS error falls from about
0.810 to 0.724. The denominator change makes the C05 clean-input and hybrid
controls important for distinguishing accumulated drift from new local error.
This observation does not establish which rounding difference caused the drift.

## Exact scope and uncovered routes

The patch changes one unique source anchor in each of the three headers.
`fusedTransitionK`'s observed `MT==1` branch is selected by its `pv[i]` residual
anchor. Its distinct `MT>1` epilogue is unchanged. The BF16 guards apply to
instantiations of these selected epilogues; there is no additional runtime
shape or candidate flag.

The following other routes are unchanged and therefore are not covered by
this hypothesis test:

- `triOutK`, `triOutSK`, other small-set triangle outputs, and fallback `gatedAddK`.
- `gridOutSK`, persistent `gridOutPK`, tensor-core-specific output families,
  direct BF16 GEMMs with `beta=1`, and FP16-update `rowOut16`/`addGridK` paths.
- Transition small-set/split/tensor-core families, `MT>1`, wider-channel BF16
  `beta=1` projections, and the unfused fallback transition.
- The single-track residual and all original Nucleo/CuEq implementations.

No weights, normalization, attention formula, masks, gating formula, layout,
launch geometry, native scratch policy, or runtime precision flags are changed.
The existing native mixed contract remains BF16 pair storage and FP32 single
storage. Production comparisons retain `fast=1`, `tf32=1`, legacy stream 1 and
the existing thresholds. A strict FP32 control must retain its original flags.

## Build, ABI and provenance

`build.py` reads the immutable C01 stack and native headers, creates a new
attempt directory, and patches only that copied header tree. It appends an
exact pinned copy of [C05 precision_api.cuh](../c05/precision_api.cuh), retaining
the dynamic-weight-count ABI, full-stack run and six-stage diagnostic run.
The `stage_first=0, stage_count=6` diagnostic still invokes the original
`runBlock` helper; partial ranges use its verified original stage statements.

**C06 is always the rounding candidate.** `native_stack_set_candidate(0)` is
retained for compatibility with the C05 runner and does not switch C06 back
to the unmodified baseline. A matched baseline uses the separate immutable
C03/C05 library. No C03 candidate or C04 attention source is included.

The original source must match all of these pins before compilation:

| Input | Pin |
| --- | --- |
| Native revision | `65305ff4581d8ce48e159741ff84da24a31ff04d` |
| cpp revision | `91cd02173fc13bca227ce3a5d749396fd86a508b` |
| C01 stack source SHA-256 | `4c317571e9b8d2fd702c70b38ddc10096f69e8a7f07225eaac3b1d665c6e33a0` |
| Original 30-file native tree SHA-256 | `b0fceca1389ed0f576b0a072e3b2ba43a39a92c44df87a1d27b99d8d2a7a8015` |
| Original 87-header cpp tree SHA-256 | `615837b378dc282f05203347ca65eff61260a5e89cdfd63b7a48a77fe0a21858` |
| C05 precision API SHA-256 | `74f5675a21935868fd7abdb200182c790f4cbac357dfc542b3a762964aa5809d` |

Generated header contents and the complete candidate tree are also pinned:

| Header | Original SHA-256 | Candidate SHA-256 |
| --- | --- | --- |
| `fused256.cuh` | `7a696e8133efbf38a149f6775cfe80543c33b308e5b2ad71eaca6028ac16a544` | `568c0c96682b7f9df8851caaa3dac2dabeb54c4c3d830a973789d7840a989f19` |
| `fusedtriangle.cuh` | `d07869dfa64a38733781e6deb95f29fb3c003ef2b0b854ae405f8547c309e1a5` | `30c7e556c48f561777146bd45ecbbd6c19e771396e789afc399070b4ca573bae` |
| `fusedtransition.cuh` | `86fcc4cf396aad3939407a74f120e9b492047445cfa7616f62423a145e065520` | `386fe14172fa1262a32daac653048111d40952768cf45a45f73754a62607f2b7` |

Candidate tree SHA-256:
`b0ae4eecb859fc7555d561457d6397a663e294ba9135bebf96cdcd6b856403aa`.
Tree hashes use sorted relative POSIX paths and file SHA-256 values, encoded
as `path<TAB>sha256<NEWLINE>`. Build-time checks require exactly the declared
three files to differ. Every replacement anchor must occur exactly once.

Each `build_receipts/<UTC timestamp>/` retains the baseline stack, copied API,
build script, this document, generated translation unit, native source tree,
`residual_rounding.patch`, export map, compile log and build receipt. The
receipt records the command, inputs, original and candidate source hashes,
generated-output hashes and successful library hash. The compiler flags match
C05/C03: `-O1 -std=c++17 -gencode=arch=compute_89,code=sm_89`, per-thread default
stream compilation and the same hidden-symbol/linker flags. Explicit native
stream handles remain authoritative. `CUDA_HOME` and `CXX` are supplied by the
root controller's pinned environment.

## Static checks and command record

Authoring date: 2026-12-16. Only `build.py` and this document are new tracked
deliverables for this subtask. The local static transformation read the pinned
checkout at `/private/tmp/nucleo-cuda-review-20261216/colabfold-cuda/af3/src` and
generated modified strings in memory. The three diffs and their hashes were
reviewed; no pinned file was written. Ruff and mypy validate the Python build
driver. No CUDA stubs, numerical emulation or compiler invocation are used in
these static checks.

Source-only validation command, working directory arbitrary; output terminal
only. The module path below is the authoring staging location:

```sh
python3 - <<'PY'
import hashlib, runpy
from pathlib import Path
m = runpy.run_path('/private/tmp/nucleo-c06-candidate/build.py')
src = Path('/private/tmp/nucleo-cuda-review-20261216/colabfold-cuda/af3/src')
hashes = m['source_hashes'](src)
for name in sorted(m['PATCHES']):
    changed = m['patch_source_text'](name, (src / name).read_text())
    hashes[name] = hashlib.sha256(changed.encode()).hexdigest()
    assert hashes[name] == m['PATCH_OUTPUT_SHA256'][name]
assert m['tree_digest'](hashes) == m['PATCHED_TREE_SHA256']
print('Three unique replacements and complete generated-tree pins verified')
PY
```

The later build command is **not executed in this authoring subtask**. From
`plans/full-intron-folding/nucleo_native_path_20261216/cycles/c06`, under the
root-approved C03 toolchain/environment:

```sh
../c03/.venv/bin/python build.py
```

It produces an immutable attempt receipt and the current C06 `stack_stage.so`
and `build.json`. Root must compare C06 against C05 on identical real inputs,
weights and six-stage prefixes, preserving absolute and relative error
diagnostics, the unchanged numerical limits, and the existing memory controls.
Compilation success alone cannot establish a numerical or performance benefit.
