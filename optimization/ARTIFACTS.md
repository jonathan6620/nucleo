# Source snapshot and retained artifacts

The public fork stores source and technical documentation. The complete original
study remains intact at:

- Mac: `/Users/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216`
- Dell: `/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216`

`SOURCE_MANIFEST.json` records original relative paths, byte counts and SHA-256
for the copied source. Copies preserve the original bytes. `RESULTS.json` records
selected evidence hashes and the original study-relative paths; those evidence
files are retained locally, not embedded in this repository.

The snapshot excludes predictions, input sequences, checkpoint tensors,
serialized activations/features/RNG payloads, compiled shared objects, CuEq
compiler artifacts, traces, environments and full study/audit ledgers. It does
not claim to be a self-contained reproduction package. Dependencies and build
scripts require their historical receipts and fixtures until portability work
is completed.

Key retained prerequisites:

| Artifact | Location relative to the original study |
|---|---|
| Canonical diffusion weight export/index (813 MB payload, Dell) | `native_port/exports/diffusion_identity_20261216T181434Z/identity/` |
| Original source staging receipt and staged Dell tree | `native_port/denoiser_sources/attempt01.receipt.json`, `native_port/denoiser_sources/attempt01/` |
| Native denoiser build receipt/binary (Dell) | `native_port/denoiser_builds/attempt01/` |
| Actual denoiser capture | `cycles/c19/export_capture_attempt01/n128_capture/` |
| Latest failed denoiser comparison | `cycles/c19/export_compare_attempt02/` |
| Full-prediction outputs and initial RNG | `cycles/c20/export_attempt01/n128/` |
| Normalization diagnostic and original compiler evidence | `cycles/c18/export_attempt01/`, `cycles/c18/review_inputs/` |
| Sigmoid candidate build/review evidence | `cycles/c21/` (GPU comparison not launched) |
| Toolchain, source archives and compiled cycle artifacts | `cycles/c01/` on Dell |

The fork's `optimization/cycles/c01/native_source` git submodule pins
colabfold-cuda. Initialize recursively to obtain its pinned C++ dependency.
Its Beer-Ware license and third-party notices remain in that repository;
Nucleo's existing Apache-2.0 and Protenix notices remain at the fork root.
The candidate source also derives from those CUDA implementations: see
[LICENSE-COLABFOLD](LICENSE-COLABFOLD). No NVIDIA CuEq compiler binaries are
redistributed by this snapshot.

Before resuming, verify the source/evidence hashes, restore only the required
fixtures, and review scripts for absolute study paths and external helper
imports. The complete original archive and remote environments remain the
reproduction authority for historical runs. No artifact cleanup was performed.
