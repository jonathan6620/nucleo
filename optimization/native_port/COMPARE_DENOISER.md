# Isolated FP32 denoiser: capture and comparison

Prepared 2026-12-16. This is a unit comparison on an actual-derived CP11 prefix
crop, not a full CP11 prediction, sampler replacement, or whole-fold speed test.
The original N1434 protocol enables shared diffusion caching and efficient
fusion. The first native ABI is explicitly **uncached**. Its timing comparison
is eligible only after the original cached and uncached outputs pass the same
strict gates on identical inputs; it does not remove the production cache's
advantage from a claimed production baseline.

`compare_denoiser.py capture` constructs the declared CPU crop, runs the
unmodified original runner through all 10 recycles and the original sampler to
its first real `DiffusionModule` entry, and stops before executing that entry.
`compare` runs in a fresh process with only the original diffusion module and
the native denoiser resident. No full Nucleo model or native sampler is resident
in that comparison process.

## Input provenance and named crop

The raw CPU preflight is
`capture_env/attempts/preflight03/cpu_features/cpu_preflight.json`, SHA256
`d6c5da6d4afc6e465efe5bfc68a45e59ec084d4f7b3c61157ed9a2a6fd4e1b7e`.
Its adjacent `raw_cpu_features.pt` remains on Dell: SHA256
`ce45b9bfadf33d0a3018390527467d7d30282403c1d150b85dbe1ad599e6f079`.
All 52 feature tensor values, shapes and dtypes match the retained parent
`export/capture_log/features.A101.json` exactly (inventory SHA256
`db0828feb27e85b5a17a4403180f857b66b475db5362ed8fc4fa9cfad49aae01`).
The complete data tree contains 64 tensor objects and 16 top-level fields.
The code verifies that tree before cropping and rejects unknown fields.

The crop selects token indices `0..N-1`, for N128 or N256, and every original
flat atom belonging to those tokens, preserving atom order. These are RNA
prefix execution tests; they do not represent all four parent chains. The
explicit field rules are:

| Fields | Operation |
|---|---|
| `asym_id`, `entity_id`, `sym_id`, `token_index`, `residue_index`, `restype`, `deletion_mean`, `profile`, `has_frame`, `frame_atom_index` | Select token axis 0. Preserve chain, residue and category values. |
| `atom_to_tokatom_idx`, `atom_to_token_idx`, `distogram_rep_atom_mask`, `entity_mol_id`, `is_dna`, `is_ligand`, `is_protein`, `is_rna`, `modified_res_mask`, `mol_atom_index`, `mol_id`, `pae_rep_atom_mask`, `plddt_m_rep_atom_mask`, `ref_atom_name_chars`, `ref_charge`, `ref_element`, `ref_mask`, `ref_pos`, `ref_space_uid` | Select flat-atom axis 0; retain all element/name/category columns and original reference availability. |
| `msa`, `msa_mask`, `deletion_matrix`, `deletion_value`, `has_deletion` | Select token axis 1, retain all 16,384 MSA rows. |
| `contact_map`, `contact_map_mask`, `token_bonds` | Select both token axes 0/1. |
| `rna_pred_distogram`, `rna_pred_distogram_mask`, `rna_pred_expdist` | Select token axes 1/2; retain every template and distribution channel. |
| `template_coords`, `template_coords_mask` | Select token axis 1, retain all four template slots. |
| `bond_mask` | Select both original flat-atom axes 0/1. |
| `n_templates`, `resolution`, all alignment-count fields listed in `UNCHANGED` | Preserve values and dtypes. |

`atom_to_token_idx` is remapped through the selected token map.
`frame_atom_index` contains global flat-atom indices, so nonnegative entries
are remapped through the retained atom map; `-1` remains `-1`. A removed frame
reference is an error, not an invitation to mask or replace it. The twelve
top-level count tensors are recomputed from their named meanings. Sample and
entity metadata remain present. Original `forward` generates relative
positions and local atom-window features from this complete cropped input.
No feature axis is inferred from its length.

The full `bond_mask[22712,22712]` alone occupies 4,126,679,552 bytes as int64.
The original runner transfers the whole input dictionary before forward;
therefore the full raw input is not admitted to the Dell merely because a
trunk-only experiment fit. CPU cropping occurs before that transfer. All crop
fields, including the smaller atom bond matrix, remain in the original input.

Source anchors in original revision
`030a0045a32b4961a38cdaddc690b4726255287a`:
`nucleo/data/core/featurizer.py:182,214–241,337–367,522–535,669–674`;
`nucleo/data/infer_data_pipeline_rna.py:225–281`;
`nucleo/model/nucleo.py:1110–1139`;
`runner/predict_rna.py:501–522`. The complete original source-tree hash is
`f1d78b9c63c12b1a44f7a7ca8a8868dd664eaa3481ca031e5e1a5fbb842fe7c6`.

## Actual first-call capture

The captured per-target N1434 configuration is retained; only `dump_dir`
changes to the attempt directory. In particular: BF16 trunk, original CuEq
0.9.1, FP32 diffusion/cache preparation (`skip_amp.sample_diffusion=True`),
TF32=True, shared cache=True, efficient fusion=True, sample1 and sample chunk1.
The code does not recalculate precision or cache settings from the smaller N.
It rejects inference dropout and atom-template mode other than `input`.

This derived protocol reseeds with original `seed_everything(101)` immediately
before `runner.predict`, after model loading. It records that RNG state and
the first-denoiser-entry RNG state. It is explicitly **not** a replay of the
parent RNG state after its original featurization. The sampler and schedule
implementations are unchanged.

A scoped Python profile observer copies the real
`get_pairformer_output` return before shared-cache preparation. A stack hook
requires exactly ten Pairformer calls. A scoped denoiser pre-hook binds the
actual original forward signature, saves all arguments and verifies every
direct float input/cache is FP32. The original cached entry has
`z_trunk=None`; retaining the actual preceding trunk output is necessary for
the declared uncached control. Hooks/profile callbacks restore in `finally`.
No model method or sampler is replaced. Source anchors:
`nucleo/model/nucleo.py:723–795`, `nucleo/model/generator.py:186–229`,
`nucleo/utils/torch_utils.py`'s autocast-disable decorator.

Capture outputs are `crop.json`, `entry.pt` and `result.json`. The latter
records resolved runner/model configurations, complete CPU tensor inventory,
source/checkpoint hashes, numeric environment, observed recycle count and
content hashes. No actual denoiser output exists until the comparison process
executes the captured call.

## Comparison gates

The original module is constructed with the captured resolved diffusion config.
All 769 FP32 source tensors are reconstructed losslessly from the 737 canonical
records; every source hash is checked against the actual export ledger before
loading, and every original resident tensor is checked again. No checkpoint
tensor is omitted or rounded. The single native DSO checks the independent
build-receipt pin and canonical index/payload pins through the strict wrapper.

Before and after native warmup, the harness copies each of the 737 retained
canonical device operands D2D into Torch-owned audit buffers and checks exact
bytes. It checks all nine map/presence descriptors, the sequence/dense masks,
reference-feature concatenation and all six derived FP32 pair-projection
folds. Other existing native adaptive-LN folds remain declared derived FP32
arithmetic; final strict output gates decide their adequacy. These are not
silently asserted to be arithmetic-identical to the original implementation.

The original captured-cache, original uncached and native uncached arms run
on original, changed-coordinate, changed-sigma and original-reset panels.
Changed coordinates reverse original flat-atom coordinate order; changed
sigma is 0.75 times the captured positive sigma. These are explicit sensitivity
controls, not additional sampler draws. Both changed panels must change every
arm's output, and each reset must match that arm byte-for-byte. All three
pairwise comparisons must satisfy parent `relative_rms <= 1e-4` and
`scaled_max <= 1e-3`; bitwise equality is reported separately. Gate failures
save diagnostics and authorize no timings.

Thirty-six original module boundaries are observed: conditioning, encoder,
bridge projection, all 30 atom/token transformer blocks, final token norm,
token transformer aggregate and decoder. Observed and unobserved original
outputs must be byte-identical. `original_boundaries.pt` preserves those CPU
values. The current native ABI exposes retained operands and gathers, not
corresponding internal activation taps; this limitation is explicit.

Each native operation includes `prepareDiffusion` and `denoiseStep`. Borrowed
feature owners stay alive; the wrapper validates shape/device/version/pointers
and retains asynchronous x/sigma/output owners until explicit synchronization.
The harness admits only the original Torch default stream and explicit native
legacy stream1. There is no graph, AMP, FP16 mirror, sampler cache or output
conversion inside either measured operation.

After numerical gates, exact-shape warmups freeze native scratch/weight/pointer
tokens and Torch allocation/free/retry/OOM counters. Native source guards
reject VMM buffers/direct paging and scratch growth; `preparation_calls` must
equal `2*warm_calls + step_calls`. NVML samples enforce at least 1 GiB free and
no foreign compute process. A separate two-window trace must contain kernels
and no host/device transfers, allocation, mapping, release, unified-memory or
page-fault events. Driver-event coverage is reported, not assumed complete.
Trace admission precedes six alternating timing pairs. Both arms reset the
same fixed buffers outside event/wall timing, discard returned GPU outputs
consistently, and synchronize after timing. No timed loop retains obsolete
original outputs. No cached-production or whole-fold speed conclusion follows
from the uncached pair ratio.

## Serialized commands

Root owns GPU admission, audit dispatch, lock and timeout. These commands have
not been executed by the implementation agent. Run each token cell and each
phase in a fresh process; use new output directories. First stage an isolated
source copy and add the already-built original LayerNorm binary. All 107
original source hashes remain unchanged; C03 is read only. On Dell:

```sh
cd /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
source native_port/capture_env/env.sh
native_port/capture_env/.venv/bin/python -B - <<'PY'
from pathlib import Path
import hashlib
import shutil

study = Path.cwd()
source = study / "native_port/capture_env/nucleo_source"
target = study / "native_port/denoiser_sources/attempt01"
binary = study / "cycles/c03/layernorm_cache/2.8.0_cu128_12.8_sm89/fast_layer_norm_cuda_v2.so"
expected = "425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a"
assert not target.exists()
assert hashlib.sha256(binary.read_bytes()).hexdigest() == expected
shutil.copytree(source, target, ignore=shutil.ignore_patterns(".git", "__pycache__"))
destination = target / "nucleo/model/layer_norm/fast_layer_norm_cuda_v2.so"
assert not list(destination.parent.glob("fast_layer_norm_cuda_v2*.so"))
shutil.copyfile(binary, destination)
assert hashlib.sha256(destination.read_bytes()).hexdigest() == expected
print(destination)
PY
export NUCLEO_KERNEL_CACHE="$PWD/native_port/denoiser_sources/unused_layernorm_cache"
export TORCH_EXTENSIONS_DIR="$PWD/native_port/denoiser_sources/unused_torch_extensions"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
native_port/capture_env/.venv/bin/python -B native_port/compare_denoiser.py capture \
  --source "$PWD/native_port/denoiser_sources/attempt01" \
  --tokens 128 \
  --preflight "$PWD/native_port/capture_env/attempts/preflight03/cpu_features/cpu_preflight.json" \
  --preflight-sha256 d6c5da6d4afc6e465efe5bfc68a45e59ec084d4f7b3c61157ed9a2a6fd4e1b7e \
  --output "$PWD/native_port/denoiser_captures/attempt01_n128"
```

Root must inspect the successful capture receipt and freeze its SHA externally
before comparison. Substitute that hash for `ENTRY_RECEIPT_SHA256`:

```sh
native_port/capture_env/.venv/bin/python -B native_port/compare_denoiser.py compare \
  --source "$PWD/native_port/denoiser_sources/attempt01" \
  --tokens 128 \
  --entry "$PWD/native_port/denoiser_captures/attempt01_n128" \
  --entry-sha256 ENTRY_RECEIPT_SHA256 \
  --library "$PWD/native_port/denoiser_builds/attempt01/denoiser.so" \
  --build-receipt "$PWD/native_port/denoiser_builds/attempt01/build.json" \
  --build-sha256 667f304969d23b2211e62584543ea5188984056b5b9401f38dcb3549972fc635 \
  --index "$PWD/native_port/exports/diffusion_identity_20261216T181434Z/identity/weights.json" \
  --weights "$PWD/native_port/exports/diffusion_identity_20261216T181434Z/identity/weights.bin" \
  --output "$PWD/native_port/denoiser_comparisons/attempt01_n128"
```

Native binary SHA256:
`f8a1e91c1f85c78db9344de2c503a8eca318612f061b216df45d8ac07abd5d41`.
The original LayerNorm cache binary must be
`425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a`;
the harness loads the verified adjacent prebuilt extension with `importlib`
and explicitly fills the original loader's `_KERNEL` cache. Import failure
raises before any call can fall back to compilation. The `.so` path and hash
are recorded separately from the unchanged original source tree. Neither the
C03 cache nor the fresh capture-environment cache is a build destination. The
same isolated source/cache/device-order environment is required in both fresh
processes. Root decides
whether to admit N256 after N128. A full N1434 capture, shared native caching,
sampler integration and complete end-to-end comparison remain separate work.

Local validation: Ruff lint/format and strict mypy; named field coverage and
actual preflight schema checked; independent crop/capture source review passed.
No local Torch runtime, original forward, native numerical test or GPU timing
was performed by the implementation agent.
