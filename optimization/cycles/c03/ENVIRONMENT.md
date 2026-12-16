# C03 isolated production-backend environment

Dell C03 `.venv` is ready for separately audited GPU tests. CPU imports of
CuEquivariance triangle attention and multiplication succeeded, and
`torch.cuda.is_initialized()` remained false. Every installed C01 package version
is preserved. C01 project and lockfile hashes are unchanged.

Use this exact Dell setup; these commands do not select or hide a GPU:

```sh
study=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
source "$study/cycles/c01/toolchain/env.sh"
source "$study/cycles/c01/headers/env.sh"
export PYTHONPATH="$study/cycles/c01/nucleo_source"
export NUCLEO_KERNEL_CACHE="$study/cycles/c01/headers/kernel_cache"
"$study/cycles/c03/.venv/bin/python" YOUR_AUDITED_SCRIPT.py
```

Python is 3.12.3, Torch 2.8.0+cu128, and Triton 3.4.0. The existing original
fused LayerNorm cache is ABI-compatible with these unchanged Torch dependencies;
its compiled/imported check is recorded in C01 `headers.json`. No LayerNorm
fallback or kernel source change is introduced by this environment.

## Added packages

| Package | Candidate wheel bytes |
| --- | ---: |
| `cuequivariance==0.9.1` | 269,242 |
| `cuequivariance-ops-cu12==0.9.1` | 31,117,303 |
| `cuequivariance-ops-torch-cu12==0.9.1` | 402,306 |
| `cuequivariance-torch==0.9.1` | 205,915 |
| `opt-einsum==3.4.0` | 71,932 |
| `platformdirs==4.15.1` | 95,574 |
| `tqdm==4.70.2` | 80,326 |

The seven additional Linux wheels total 32,242,598 bytes. An initial direct-URL
installation did not populate uv's registry-source cache entry. The retained
receipt records that failure. All old C01 packages were then installed from
cache with offline sync before resolving the small new registry entries.
The conservative two-pass wheel download bound is 64,485,196 bytes, plus small
metadata, below the 200 MB limit. No system package or C01/C02 environment was
changed. The lock also records platform-conditional dependencies such as
Colorama; they are not added to the Linux environment unless applicable.

[environment_receipt.json](environment_receipt.json) contains exact commands,
wheel URLs/hashes, all installed package versions, preserved C01 hashes, and
CPU import evidence. [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) are
recovered locally and hash-verified against that receipt.

## Reuse and scope

From any Dell directory, the frozen environment can be synchronized from its
now-populated cache with:

```sh
/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/dell_xps/.bootstrap/bin/uv \
  sync --frozen --offline --no-dev --python /usr/bin/python3.12 \
  --directory /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03
```

The exact original production settings and source evidence are summarized in
[C02 preparation](../c02/PREPARATION.md): CUDA BF16 autocast, original FP32
parameters, CuEq multiplication/attention, TF32 on, eval/no-grad, inplace-safe
execution, and chunk size 256. Actual captured activations are BF16.

The archived original full-model profile used Torch 2.7.1+cu128 and Triton 3.3.1.
This isolated environment deliberately preserves current C01 versions for a
paired comparison; it does not recreate that historical framework build.
CPU import success is not GPU kernel selection, numerical parity, memory-fit,
or performance validation. No GPU operation was run during this environment
preparation.
