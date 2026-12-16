"""Audited C19 comparison entrypoint and complete artifact recovery."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REMOTE = (
    "/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216"
)


def remote_command() -> str:
    return (
        "cd "
        + shlex.quote(REMOTE)
        + " && . native_port/capture_env/env.sh"
        + ' && export NUCLEO_KERNEL_CACHE="$PWD/native_port/denoiser_sources/'
        'unused_layernorm_cache"'
        + ' TORCH_EXTENSIONS_DIR="$PWD/native_port/denoiser_sources/unused_torch_extensions"'
        + ' PYTHONPATH="$PWD/native_port/denoiser_sources/attempt01:$PWD/native_port"'
        + " CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0"
        + " OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4"
        " LAYERNORM_TYPE=fast_layernorm"
        + " && unset CUEQ_TRITON_TUNING"
        + " && timeout --kill-after=10s 1400s native_port/capture_env/.venv/bin/python"
        " -B cycles/c19/compare_driver_v2.py"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    command = remote_command()
    if args.print_command:
        print(
            json.dumps(
                {
                    "ssh_argv": ["ssh", "dell-xps", command],
                    "cell_seconds": 1200,
                    "remote_seconds": 1400,
                    "local_ssh_seconds": 1450,
                    "recovery_seconds": 300,
                },
                indent=2,
            )
        )
        return 0
    manifest = json.loads((ROOT / "compare_manifest.v2.json").read_text())
    if manifest["output"] != "export_compare_attempt02":
        raise RuntimeError("Unexpected comparison output")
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
