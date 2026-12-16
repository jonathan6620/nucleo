# Actual CP11 CPU feature readiness

The separate capture environment is ready. All **52 parent feature tensors match
exactly** in fieldset, shape, dtype and SHA256. The original CPU pipeline produced
1,434 tokens, 22,712 atoms, four chains and 16,384 MSA rows. Six serialization
regression tests passed before featurization. No GPU, runner/model initialization
or forward was executed. C03 environment/cache checks were unchanged.

The frozen [uv.lock](uv.lock) has 63 records (62 distributions), retaining all 43
C03 versions. Its SHA256 is
`e4b83ea58914163158b0457e6bcb3ab24c8b40c3bec6aef2fd1c7dd6b224171f`.
Use [readiness.json](readiness.json),
[environment_receipt.json](environment_receipt.json) and the complete
[feature inventory/config receipt](attempts/preflight03/cpu_features/cpu_preflight.json).

The 31.31-second feature step had an observed CPU VmHWM of 9,044,123,648 bytes;
minimum available RAM was 21,600,899,072 bytes. Hashing used bounded 8 MiB chunks.
The complete CPU payload is **Dell-only**, 4,993,289,285 bytes, SHA256
`ce45b9bfadf33d0a3018390527467d7d30282403c1d150b85dbe1ad599e6f079`, at
`native_port/capture_env/attempts/preflight03/cpu_features/raw_cpu_features.pt`.
This is a CPU feature artifact, not an RNG replay bundle or denoiser input.

[ccd_assets.json](ccd_assets.json) records new official CCD provenance:

| Asset | Bytes | SHA256 |
|---|---:|---|
| components.v20240608.cif | 427,767,290 | `7240b17369ccfbbcc86e2d02dc8c9db59f46c32e0420f58889c6c121c60bfef0` |
| components.v20240608.cif.rdkit_mol.pkl | 125,903,802 | `2d6caced2d26c62015115a1d0a50f4106755a300e0c2a2d2b5c101c9038dcbcd` |

The first single-stream transfer timed out; checked HTTP ranges resumed its
213,221,376-byte partial. Every segment required the same ETag, exact 206 range
and length; merged files were hashed and independently rehashed by preflight.
Both failed attempts, the original partial, and successful receipts remain on
Dell. [RECOVERY.json](RECOVERY.json) verifies 100 small files/644,201 bytes locally.
No CCD, environment or raw-feature payload was transferred to the Mac.

The final controller ran with CUDA hidden under `dell_xps/gpu_cycle.lock` and
released it at **2026-12-16 18:50:36.578775 UTC**. Exact commands, bounds, memory
samples and telemetry are in [run.json](attempts/preflight03/run.json). Invocation
from the Dell study root, using a new immutable output directory for a future run:

```sh
CAPTURE_ENV_ROOT=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/native_port/capture_env
timeout 450s /usr/bin/python3.12 "$CAPTURE_ENV_ROOT/run_preflight.py" \
  --output "$CAPTURE_ENV_ROOT/attempts/preflight03"
```

For a separately authorized later capture, source [env.sh](env.sh). It selects
the new `.venv`, original source view and fresh LayerNorm/extension caches, and
the existing C01 compiler/header environment. It does not set CUDA visibility.
The complete raw input's 4.13 GB `bond_mask` is not admitted for GPU transfer.
Named-axis N128/N256 cropping, preservation of the N1434 FP32 diffusion/confidence
policy, and actual post-recycle/denoiser-entry capture remain separate audited
work. The older [ENVIRONMENT.md](ENVIRONMENT.md) and versioned capture plans retain
the preparation history; they do not authorize a full raw-data GPU capture.
