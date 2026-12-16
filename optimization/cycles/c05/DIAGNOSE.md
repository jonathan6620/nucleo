# C05 final-block precision diagnosis

`diagnose_precision.py` is an untimed diagnostic for the actual 48 trained
Pairformer blocks at N128 or N256. It uses the existing C03 environment, original
CuEq 0.9.1 BF16/autocast reference, and isolated original fused LayerNorm cache.
This preparation ran CPU checks only. The root study audit owns compilation and
serial GPU execution.

## Existing evidence and question

The C03 production result fails the unchanged pair relative-RMS threshold at
block index 47. The recorded original pair transition sharply reduces signal
RMS. Between the ends of blocks 46 and 47:

| Tokens | Reference pair RMS | Native relative RMS error | Derived absolute RMS error | Maximum absolute error |
| --- | --- | --- | --- | --- |
| 128 | 109.137 -> 42.382 | 0.007424 -> 0.017074 | about 0.810 -> 0.724 | 56 -> 56 |
| 256 | 111.500 -> 41.285 | 0.007306 -> 0.018124 | about 0.815 -> 0.748 | 48 -> 48 |

These values show the role of a smaller denominator; they do not establish that
the last block introduces a new arithmetic fault. Original result files remain
unchanged. Their local SHA256 values are:

- N128: `6783b65294c20e0e44bd98ed76ddeb37b83c157fedc70fd785e1995005e9b68f`.
- N256: `cc38e387ede7a547023d482b96fe79c4b18d56349d8a4447151364b68329b4ae`.

## Diagnostic comparisons

1. Run original blocks 0 through 46 to obtain the actual original prefix input
   for block 47; save it on CPU. Run original block 47 for the full reference.
2. Run the full native 48-block stack and retain its cumulative error. Run native
   first 47 and save both its raw FP32 single and BF16 boundary single. The split
   native 47+1 dispatch must exactly reproduce the one-call native result.
3. Test the conservative hybrid: native first 47, explicitly convert its single
   boundary to BF16, then execute the untouched original BF16 last block. Compare
   that full output with the original full stack.
4. For each of six last-block stops, reset both arms to the **same original
   prefix input** from step 1. Compare cumulative local stages: outgoing,
   incoming, attention1, attention2, pair transition, and single track. Save the
   paired CPU tensors and the raw native FP32 single at every stop.

The original six-stage function is copied exactly from parent `stages.py` and
verified by text hash `7a57faeac4be315800f4024be2d0760baecaaebb78bc51c63bc547228e712a3f`.
It preserves residual additions, BF16 rounding, in-place flags, and the two
ending-node transposes. Stop 6 must exactly reproduce actual
`PairformerBlock.forward`. The native six-stage prefix must exactly reproduce
its unchanged full-block API from the same input.

The C05 diagnostic ABI is:

```c
int native_stack_run_stages(void* z, void* s, const void* pair_mask,
  const void* seq_mask, int n, int block_index, int stage_first,
  int stage_count, int fast, int tf32, void* stream);
```

Calls use block index 47, `stage_first=0`, `stage_count=1..6`, fast 1, TF32 1,
legacy-default stream handle 1, and selector flags 0. Native arithmetic retains
FP16 internals, a different LayerNorm, and the FP32 single residual; it is not
identical BF16 arithmetic. The native single is converted to BF16 only for the
observed output/boundary, not between native stages or native blocks.

All original 48 blocks and all native weights remain resident if the audited
shape fits. The inherited guard requires at least 1 GiB observed free memory,
no other GPU compute process, inactive VMM, and no native short-pair fallback.
The first full native evaluation warms all stages; allocation/release counters
must then remain stable. CuEq dispatch is observed separately from kernels,
and explicit Torch fallbacks are rejected. No speed timings are collected.

## Outputs and interpretation

`result.json` contains source/data/binary pins, backend calls, stage and cumulative
errors, reference and observed RMS, absolute RMS error, scaled maximum, resource
guards, and snapshot hashes. Eleven `.pt` files retain original/native prefixes,
full outputs, the hybrid output, and six paired stage snapshots. Expected tensor
storage is about 75 MB at N128 and 292 MB at N256.

Limits remain parent `tolerances.fast`: relative RMS <= 0.01 and scaled maximum
<= 0.05 for both single and pair. Finite numerical failures are retained as
findings. Exit 0 / `status: complete` means diagnostic execution completed; it
does **not** mean parity passed. Explicit findings report local-stage, cumulative
native, and hybrid pass status independently. Exit 2 / `blocked` means a source,
execution, backend, non-finite, memory, or dispatch-consistency problem.

## Audited command

Run from `/home/jward` on Dell after the parent audit, using a new output folder:

```sh
study=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
source "$study/cycles/c01/toolchain/env.sh"
source "$study/cycles/c01/headers/env.sh"
export PYTHONPATH="$study/cycles/c01/nucleo_source"
export NUCLEO_KERNEL_CACHE="$study/cycles/c03/layernorm_cache"
PYTHONDONTWRITEBYTECODE=1 "$study/cycles/c03/.venv/bin/python" -B \
  "$study/cycles/c05/diagnose_precision.py" \
  --library "$study/cycles/c05/stack_stage.so" \
  --weights "$study/cycles/c02/prepared/weights48" \
  --states "$study/cycles/c02/prepared/stack_states.pt" \
  --capture "$study/cycles/c01/prepared/capture.pt" --tokens 128 \
  --prior-result "$study/cycles/c03/export_production_attempt01/n128_d48/result.json" \
  --output "$study/cycles/c05/export_attempt01/n128"
```

The second cell changes tokens/prior result/output to 256. `--prior-result` is
optional; when supplied its hash and previous last-block/cumulative errors are
retained in the new receipt. The script checks actual states/export ordering and
pins the C03 support module (`c63ceec1afb592922e7135aea69a3e616fe60cfe7c84e0e8a4cb6fc0fbafc916`).
LayerNorm remains the isolated C03 binary
`425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a`.

## CPU preparation checks

On 2026-12-16, Ruff and mypy passed. A GPU-hidden C03 Python process checked the
embedded parent function hash, expected six-stage call counts, BF16 preservation,
asymmetric ending-node transpose/residual behavior, and exact equality with the
actual original forward body using deterministic CPU stand-ins for its modules.
It also checked zero-error absolute/relative metrics. CUDA remained uninitialized.
This validates harness control flow; actual kernel parity awaits the root audit.

Validated script SHA256:
`47a3ff4db1ac24421784b3a4cb4b182aacd00077147e96a7229657e9a5dd24c8`.

Local checks, from `/Users/jward/code/geneweaver-protein-dna`:

```sh
.venv/bin/ruff check plans/full-intron-folding/nucleo_native_path_20261216/cycles/c05/diagnose_precision.py
.venv/bin/mypy --ignore-missing-imports --follow-imports=skip \
  --cache-dir /private/tmp/nucleo-c05-mypy \
  plans/full-intron-folding/nucleo_native_path_20261216/cycles/c05/diagnose_precision.py
```
