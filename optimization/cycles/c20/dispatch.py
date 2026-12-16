"""Audited C20 entrypoint: one N128 full-prediction parity cell and recovery."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REMOTE = "/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216"


def remote_command() -> str:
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
        + " && timeout --kill-after=10s 1120s native_port/capture_env/.venv/bin/python"
        " -B cycles/c20/cycle_driver.py"
    )
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--print-command",
        action="store_true",
        help="Print only; no SSH, manifest read or artifact transfer",
    )
    args = parser.parse_args()
    command = remote_command()
    if args.print_command:
        print(
            json.dumps(
                {
                    "ssh_argv": ["ssh", "dell-xps", command],
                    "remote_timeout_seconds": 1120,
                    "local_ssh_timeout_seconds": 1170,
                    "recovery_timeout_seconds": 300,
                    "output": "export_attempt01",
                },
                indent=2,
            )
        )
        return 0
    manifest = json.loads((ROOT / "manifest.json").read_text())
    assert manifest["output"] == "export_attempt01", "Unexpected C20 attempt"
    try:
        result = subprocess.run(["ssh", "dell-xps", command], timeout=1170, check=False)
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
                "dell-xps:" + REMOTE + "/cycles/c20/" + manifest["output"] + "/",
                str(ROOT / manifest["output"]) + "/",
            ],
            check=True,
            timeout=300,
        )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
