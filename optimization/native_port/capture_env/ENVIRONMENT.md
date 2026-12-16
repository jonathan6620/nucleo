# Original full-runner capture environment

This separate environment prepares the actual CP11 target for a future original
Nucleo pre-predict data/RNG capture. It uses the exact 43 C03 distribution versions,
including Torch 2.8.0+cu128, Triton 3.4.0 and all four CuEq 0.9.1 packages. The new
lock has 63 records: 62 registry distributions and the virtual project. Its SHA256
is `e4b83ea58914163158b0457e6bcb3ab24c8b40c3bec6aef2fd1c7dd6b224171f`.

The five added direct feature dependencies are Biotite 1.4.0, RDKit 2025.9.3,
pandas 2.3.1, scikit-learn 1.7.1 and gemmi 0.6.7. Nineteen additional registry
packages, including their dependencies, are listed in [pins.json](pins.json).
The archived parent's Torch 2.7.1/Triton 3.3.1 environment is not reproduced;
this intentionally preserves the C03 numerical backend. The first offline lock
failure is retained separately from the successful network metadata resolution.

The Dell project is
`/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/native_port/capture_env`.
Its `.venv`, copied original `nucleo_source`, `layernorm_cache` and
`torch_extensions` are separate from C03. The checkpoint symlink resolves to the
verified C02 checkpoint SHA256
`88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51`.
The original 107-file model/runner tree remains unchanged. [env.sh](env.sh)
sets the isolated paths and sources the existing compatible compiler/header
environment; it does not change CUDA visibility.

## CPU readiness

The bounded [run_setup.py](run_setup.py) acquires `dell_xps/gpu_cycle.lock`,
requires idle GPU/compiler processes, verifies staged inputs, installs with
`uv sync --frozen`, verifies every installed distribution/import, obtains the CCD
files and runs the original CPU featurizer with `CUDA_VISIBLE_DEVICES=''`.
It never constructs a runner/model or calls prediction. It records C03 manifest
and LayerNorm-cache content hashes plus the full environment's file-stat
fingerprint before and after. This fingerprint is a mutation check, not a fresh
content hash of every installed package byte.

Setup invocation, working directory the Dell study:

```sh
CAPTURE_ENV_ROOT=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/native_port/capture_env
timeout 930s python3 "$CAPTURE_ENV_ROOT/run_setup.py" \
  --output "$CAPTURE_ENV_ROOT/attempts/20261216T183800Z"
```

The actual dispatched command uses absolute paths; `run.json` records exact
child commands, bounds, timing, package checks, telemetry and lock release. The
controller is bounded to 900 seconds and preserves failures. Each public CCD
download is capped at 1 GiB with at most one network retry. It does not retry a
deterministic feature-construction error. A new run requires a new attempt path
and explicit reconciliation of already installed/downloaded assets.

The CPU mode calls original `run()` for configuration parsing and embedded
checkpoint flags, replacing only module-level `main` before runner construction.
It invokes original `get_rna_inference_dataloader` and `reseeded_batches` with
seed 101, one sample, workers 0, supplied templates and no postprocessing. It
records both raw and per-target resolved configs. `raw_cpu_features.pt` and its
full inventory are CPU feature evidence, not a replay-ready RNG bundle.

## Actual assets

[assets.json](assets.json) pins the CP11 JSON, protein A3M, mapped template CIF
and checkpoint. [input_1434.json](input_1434.json) changes only the two file paths
from the parent's JSON. It retains RNA 744 + protein 604 + DNA 43 + DNA 43,
237 explicit contacts and the supplied RNA/protein MSAs.

The parent retained the official versioned URLs for
`components.v20240608.cif` and its `.rdkit_mol.pkl`, but no CCD content hashes.
The new `ccd_assets.json` records retrieved bytes, hashes, URLs and HTTP receipts;
these are new provenance, not retrospectively claimed parent pins. The files live
only under the new source view's `release_data/ccd_cache`. No custom CCD supplement
is needed for this standard RNA/protein/DNA input. The code-directory fallback
requires the two CCD files; a cluster file is not required on this inference path.

RNAfold/Arnie, MMseqs2 and USalign are not invoked by this supplied-contact,
supplied-MSA/template feature path. `postprocess.recipe=none` avoids OpenMM.
Optional wandb plotting is disabled. CPU preflight is the actual dependency test;
source reachability alone is not treated as proof of readiness.

## Future capture boundary

[capture_runner.py](capture_runner.py) also has `--mode runner-bundle`, which
requires separate root review/dispatch. It AST-clones only the original
`infer_predict` driver and replaces its one `prediction = runner.predict(data)`
assignment with `feature_bundle.capture_runner_inputs(runner, data, output)`.
It then exits through a dedicated `BaseException`, bypassing the driver's target
error handler. Original runner/model methods, data construction, seed order,
per-target configuration update and all work before prediction remain intact.
The helper verifies original classes/methods/source, serializes the complete CPU
data/config/RNG state, and performs no forward or transfer itself. Its unchanged
implementation and six-test receipt are linked from
[FEATURE_BUNDLE.md](../FEATURE_BUNDLE.md).

This future mode initializes the original GPU runner, so it is not part of CPU
preflight authorization. Replaying requires the independent feature-manifest SHA,
identical canonical input/config paths and the helper's final RNG restore.
The source's N1434 per-target policy uses BF16 trunk AMP and FP32 diffusion and
confidence; the captured effective settings, not an assumed default, govern later
denoiser validation. Full prediction fit/performance is not established here.

Local validation used Ruff check/format, strict mypy and two standard-library
tests that verify the unique original driver boundary and prevent any predict
call while preserving prior work. No local Torch install or GPU operation was
needed.

## First bounded setup result

The first setup released the lock at 2026-12-16 18:40:59.908573 UTC after
264.93149 seconds. The separate environment and all frozen package/import checks
passed. C03 manifest/cache hashes and the complete environment stat fingerprint
were unchanged. The first CCD transfer returned curl code 28 after its 240-second
limit; its partial remains on Dell. Feature construction did not run, so there is
no raw feature inventory or readiness claim yet. A separate checked byte-range
resume is prepared locally for a coordinated slot; this initial failure remains
visible and is not overwritten.
