# Initial native denoiser build

On16December2026, the frozen FP32 uncached crop adapter compiled on Dell in65.55seconds with GPU access disabled. All133 archived source/build files and the library passed local SHA-256 verification. [Build receipt](denoiser_builds/attempt01/build.json) records the exact compiler command, source tree, patches and generated schema. [Recovery receipt](denoiser_builds/attempt01/RECOVERY.json) binds the library and interface check.

The first dispatch stopped before compilation because the frozen exporter provenance file had not been staged. It was staged without modification; the resumed build succeeded. Both dispatch logs remain in `denoiser_builds/dispatch_records`.

The CPU-only ctypes check verified all ten declared ABI sizes/offsets, rejected a nine-word output buffer and left CUDA uninitialized. No model construction, GPU inference, numerical comparison or speed test has run. Runtime API/source review also corrected one unreachable unsupported-branch reference before compilation.

```sh
# cwd: /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
# Run under dell_xps/gpu_cycle.lock, after checking PAUSED and GPU idleness.
. cycles/c01/toolchain/env.sh
. cycles/c01/headers/env.sh
CUDA_VISIBLE_DEVICES='' CUDA_HOME=/usr/local/cuda-12.9 \
  CXX="$PWD/cycles/c01/toolchain/bin/g++" \
  cycles/c03/.venv/bin/python -B native_port/build_denoiser.py \
  --plm-source "$PWD/native_port/upstream_plm" \
  --output "$PWD/native_port/denoiser_builds/attempt01"
```

The existing attempt directory must never be overwritten; future builds require a new directory. Root supplied an independent650-second process-group timeout, and the build script bounds nvcc to600seconds. The Python wrapper retains every asynchronous call's inputs/outputs until its explicit `synchronize()` or successful synchronous rebind/warm/destroy; fixed-buffer calls reuse those owners. Producer/consumer access is restricted to the original default Torch stream for this first comparison. Unsupported modes and any native error stop reuse of that context.
