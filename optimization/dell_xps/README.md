# Dell XPS GPU development environment

The user authorized `dell-xps` as a local GPU on 16 December 2026. Hardware: RTX 4050 Laptop GPU, 6 GB VRAM, CUDA capability 8.9, about 30 GiB system RAM. This folder records a deployment readiness check, not a Nucleo scientific equivalence or performance experiment.

An isolated Python 3.12 / PyTorch 2.8.0+cu128 environment is installed at:

`/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/dell_xps`

`readiness.json` confirms exact FP32 and BF16 matrix-operation smoke checks. `native_readiness.json` confirms that the previously verified native library executes all six sections on synthetic 128-token inputs in FP32 and native mixed precision, with finite outputs. Native scratch usage was 283 MB and 300 MB respectively. These tests do not compare the native output with Nucleo and do not establish a speed ratio.

Use this device for kernel debugging, weight/layout work and small block tests. Larger inputs need measured memory admission. The current 1,434-token resident comparison used approximately 57 GiB on the A100; it does not fit on this 6 GB GPU. Full-size performance validation therefore remains on a larger GPU, with both arms tested on the same device and without offload.

The reused native binary is SHA-256 verified against the completed study. New native builds need a compatible host compiler: CUDA 12.9 is present, but the default GCC 15.2 exceeds its supported GCC 14 maximum. No compiler check was bypassed. The current prebuilt binary and PyTorch runtime work on this GPU. See [NVIDIA's Ada compatibility guide](https://docs.nvidia.com/cuda/ada-compatibility-guide/index.html) and the [official PyTorch 2.8 CUDA 12.8 wheel instructions](https://pytorch.org/get-started/previous-versions/).

## Commands

Run on `dell-xps`, from the directory above:

```sh
.bootstrap/bin/uv sync --frozen --python /usr/bin/python3.12
timeout 45s .bootstrap/bin/uv run --frozen --no-sync python smoke.py
timeout 45s .bootstrap/bin/uv run --frozen --no-sync python native_probe.py
```

The initial environment installation used `timeout 600s flock -n .setup.lock bash setup.sh`; its package/bootstrap logs and exact lock are preserved. `uv lock` was used only to create the initial lock; reuse uses `--frozen`. No system packages, drivers or existing Python environment were changed. No cloud worker was created. Both short GPU processes exited, and the final compute-process query was empty.

The local copy contains code, dependency lock, environment versions and receipts. The remote copy additionally holds its isolated environments and the native library/weights. The latter are pinned in `native_inputs.json` and checked before every native probe.
