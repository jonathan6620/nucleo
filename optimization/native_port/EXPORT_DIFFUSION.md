# CPU diffusion identity export

[export_diffusion.py](export_diffusion.py) implements the first step in
[WEIGHT_MAP.md](WEIGHT_MAP.md): an exact, reversible export of every
`diffusion_module.*` tensor from the pinned Nucleo checkpoint. It uses NumPy and
standard-library ZIP I/O, never imports Torch or executes checkpoint pickle.
No real checkpoint tensor values were exported during this implementation;
only local synthetic ZIPs and the retained metadata inventory were read.

The fixed checkpoint SHA256 is
`88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51`.
The script pins the full checkpoint size/hash, `archive/data.pkl` size/hash and
[checkpoint_metadata.json](checkpoint_metadata.json) hash. Before reading
numeric storage it verifies those identities and the explicit little-endian
marker; it also checks storage lengths, offsets and strides. It checks that
the checkpoint file identity/size/modification time stayed fixed during export.
Only a bounded transform group is resident at once.

The primary artifact preserves all 769 source tensors as 737 output records,
813,031,748 bytes of little-endian FP32. Each matrix is transposed or split as
specified; SwiGLU input matrices are concatenated in a/b order; vectors are
unchanged. Actual token block `b` becomes superblock `b//4`, inner block `b%4`.
Every transform must round-trip bitwise before its outputs are accepted.
All three inactive atom-template pair parameters remain under `nucleo.inactive`.

The original feature contract is explicit: 449 columns in
`[atom384 | restype32 | profile32 | deletion_mean1]` order, with 833 columns
for single conditioning. There is no feature permutation, category removal,
normalization folding or quantization. The 24 token blocks retain 48 separate
pair-normalization scale/projection records. Existing native atom blocks can
consume their own separate per-block scales/projections; the token-transformer
path still needs the unfolded contract described in the map.

An export directory contains:

| File | Contract |
| --- | --- |
| `weights.bin` | Concatenated transformed FP32 values, preserving the full source element count. |
| `weights.json` | Shapes, byte offsets, per-record hashes, source storage metadata and hashes, transform groups, bitwise inverse results, retained inactive roles, and explicit empty omitted/derived lists. |
| `export_receipt.json` | Success identity, code/map/metadata/checkpoint hashes, total coverage, NumPy version and output hashes. Produced only after completion. |
| `export_failure.json` | Failure evidence when an attempt already created its output directory; partial files remain. Retry into a new directory. |

The script refuses an existing output directory. The result is marked
`existing_native_runtime_ready=false` and deliberately has no stock `model.idx`:
it is a source-preserving identity artifact, not an incomplete runnable native
model. The feature/atom adapter and numerical forward validation remain pending.
No timing or full-forward correctness follows from successful weight export.

## Commands and local validation

Working directory for these commands:
`/Users/jward/code/geneweaver-protein-dna`. Dependencies are already recorded in
the repository's [pyproject.toml](../../../../pyproject.toml) and lockfile; no
environment changes were made. Validation used Python 3.12.14 and NumPy 2.4.6.
Define the study-local directory once:

```sh
port=plans/full-intron-folding/nucleo_native_path_20261216/native_port
```

Metadata-only coverage check, safe without the large checkpoint:

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python "$port/export_diffusion.py" --check-plan
```

Bounded local checks, completed 16 December 2026:

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s "$port" -p test_export_diffusion.py -v
.venv/bin/ruff check --no-cache "$port/export_diffusion.py" "$port/test_export_diffusion.py"
.venv/bin/ruff format --check --no-cache "$port/export_diffusion.py" "$port/test_export_diffusion.py"
.venv/bin/mypy --strict --cache-dir /private/tmp/nucleo-export-mypy "$port/export_diffusion.py" "$port/test_export_diffusion.py"
```

All ten tests, Ruff and strict mypy passed. Tests use asymmetric synthetic
values to verify transpose orientation, SwiGLU half ordering, exact atom-feature
split boundaries, preserved 833 columns, distinct 6×4 block routing, signed
zero/NaN bit preservation, strided ZIP reads, output bytes and guards against
hash/endianness/storage failures. Metadata tests require exact coverage of the
observed 769 tensors and reject missing, duplicate or extra source keys.

Actual export is a later CPU-window command and was **not run** here:

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python "$port/export_diffusion.py" \
  --checkpoint /path/to/verified/nucleo_post_casp.pt \
  --output "$port/exports/diffusion_identity_attempt01"
```

This reads and hashes the 1.6 GB checkpoint and writes about 0.81 GB plus JSON.
It does not load the complete model into memory, install dependencies, generate
noise, initialize CUDA or run the denoiser. The next runtime task is the
original-feature denoiser adapter, after a complete fixed-input capture and
separate audit; see [EXECUTION.md](EXECUTION.md).
