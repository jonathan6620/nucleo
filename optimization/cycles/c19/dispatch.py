"""Audited C19 entrypoint: one original-runner capture, then recover all artifacts."""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REMOTE = (
    "/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216"
)


def main() -> int:
    manifest = json.loads((ROOT / "manifest.json").read_text())
    command = (
        "cd "
        + shlex.quote(REMOTE)
        + " && . native_port/capture_env/env.sh"
        + " && export NUCLEO_KERNEL_CACHE="
        '"$PWD/native_port/denoiser_sources/unused_layernorm_cache"'
        + ' TORCH_EXTENSIONS_DIR="$PWD/native_port/denoiser_sources/unused_torch_extensions"'
        + ' PYTHONPATH="$PWD/native_port/denoiser_sources/attempt01:$PWD/native_port"'
        + " CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0"
        + " OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4"
        " LAYERNORM_TYPE=fast_layernorm"
        + " && unset CUEQ_TRITON_TUNING"
        + " && timeout --kill-after=10s 1400s native_port/capture_env/.venv/bin/python"
        " -B cycles/c19/cycle_driver.py"
    )
    try:
        result = subprocess.run(["ssh", "dell-xps", command], timeout=1450, check=False)
        code = result.returncode
    except subprocess.TimeoutExpired:
        code = 124
    finally:
        subprocess.run(
            [
                "rsync",
                "-a",
                "--partial",
                "--checksum",
                "dell-xps:" + REMOTE + "/cycles/c19/" + manifest["output"] + "/",
                str(ROOT / manifest["output"]) + "/",
            ],
            check=True,
            timeout=300,
        )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
