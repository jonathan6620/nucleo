# C03 isolated LayerNorm cache

The C03 cache is preserved and verified at:

```text
/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/layernorm_cache
```

Use `NUCLEO_KERNEL_CACHE` with that root and the existing **C03 `.venv`**.
The original helper appends `2.8.0_cu128_12.8_sm89`. The final extension is
`fast_layer_norm_cuda_v2.so`, 914,064 bytes, SHA256
`425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a`.

## Cache change mechanism

The original Nucleo cache key includes Torch version, CUDA runtime version, and
GPU architecture. It does not include the Python environment path. C01 and C03
therefore used the same tag even though C03 has a separate `.venv` directory.

Torch's extension builder generated compile/link commands with C03's absolute
Torch include and library paths. These differ from the C01 command paths;
Ninja consequently recompiled and relinked in the shared cache. The retained
`build.ninja` names C03 paths, and `.ninja_log` contains both earlier and later
compile/link command hashes. This explains the rebuilt binary without a kernel
source or numerical-policy amendment.

The C01 header receipt records the earlier binary SHA256
`f1268e721520fced5c7353ba7c8f23649fa5ecf8eba6e97ece1ccfe5a8e6ca75`.
The completed C03 result receipts retain their actual `425ce5e8...` hash.
Historical receipts and results were not changed by this repair.

The named local C01 `headers/kernel_cache` directory is absent, and the named
original remote header-build receipt contains no retained extension binary.
No exact earlier cache was available for restoration. C01 was not overwritten
or reconstructed; its current shared cache still contains the later binary.
Future C03 work uses the isolated cache. A different environment path needs its
own cache rather than sharing this directory; C04 can reuse it while executing
with the same C03 `.venv`.

## Preservation and verification

At 2026-12-16T15:31:06Z, all six files were copied byte-for-byte from the current
shared C01 cache into the new C03 directory. The pre-check snapshot is retained
as `layernorm_cache/provenance/preserved_shared_cache.tar.gz`, SHA256
`423a74706517c483b9f88f5ec4ebafbc9fcd042065d7097ac48c90eb2115450f`.
The cache directory, archive, original header receipt, probe source, log, and
verification receipt are recovered locally.

The unmodified original `torch_ext_compile.py` helper was called with explicit
capabilities `[(8, 9)]` and the new build directory. At 15:33 UTC, Ninja reported
`no work to do`; CPU extension import succeeded in 2.206 seconds. All six cache
files remained byte-identical after relocation. CUDA stayed uninitialized and
no kernel or dependent benchmark was run.

The check also verified all five original compiler-helper/kernel source hashes,
the existing toolchain environment/manifest pins, and the exact Python headers
against the C01 receipt. [layernorm_cache/receipt.json](layernorm_cache/receipt.json)
records before/after inventories, final binary hash, source/toolchain/environment
pins, effective compiler environment, and the unavailable C01 restoration.

The one-off CPU verification command was executed from `/home/jward` on Dell:

```sh
study=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
source "$study/cycles/c01/toolchain/env.sh"
source "$study/cycles/c01/headers/env.sh"
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  "$study/cycles/c03/.venv/bin/python" -B \
  "$study/cycles/c03/layernorm_cache/provenance/verify_relocation.py" \
  > "$study/cycles/c03/layernorm_cache/provenance/verify_relocation.log" 2>&1
```

The source of that completed check is retained for review; its historical
receipt/log should not be overwritten by rerunning it. The GPU-hidden setting
was confined to the CPU check and is not part of the reusable runtime setup.

Runtime setup for separately audited C03/C04 work using the C03 environment:

```sh
export NUCLEO_KERNEL_CACHE="$study/cycles/c03/layernorm_cache"
"$study/cycles/c03/.venv/bin/python" YOUR_AUDITED_SCRIPT.py
```

This supplementary note corrects the earlier shared-cache reuse assumption in
the initial environment/preparation notes. It does not alter closed results or
claim numerical equality between the two compiled binaries.
