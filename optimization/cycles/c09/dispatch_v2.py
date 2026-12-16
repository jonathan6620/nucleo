"""Audited local entrypoint for one bounded Dell cycle; always recover artifacts."""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REMOTE = (
    "/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/"
    "nucleo_native_path_20261216/cycles/c09"
)


def main() -> int:
    manifest = json.loads((ROOT / "manifest.v3.json").read_text())
    command = (
        "cd "
        + shlex.quote(REMOTE)
        + " && . ../c01/toolchain/env.sh && . ../c01/headers/env.sh && export PYTHONPATH="
        + shlex.quote(REMOTE + "/../c01/nucleo_source")
        + " NUCLEO_KERNEL_CACHE="
        + shlex.quote(REMOTE + "/../c03/layernorm_cache")
        + " OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4"
        " LAYERNORM_TYPE=fast_layernorm"
        + " && unset CUEQ_TRITON_TUNING"
        " && timeout --kill-after=10s 1800s ../../dell_xps/.bootstrap/bin/uv"
        " run --project ../c03 --frozen --no-sync python cycle_driver_v2.py"
    )
    try:
        result = subprocess.run(["ssh", "dell-xps", command], timeout=1850, check=False)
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
                "dell-xps:" + REMOTE + "/" + manifest["output"] + "/",
                str(ROOT / manifest["output"]) + "/",
            ],
            check=True,
            timeout=300,
        )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
