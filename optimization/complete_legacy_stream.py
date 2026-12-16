"""Complete only prefixes admitted by the unchanged equivalence gates."""

from __future__ import annotations

import fcntl
import os
import shutil
import subprocess
import time

from pipeline import OUT, ROOT, finalize, save


def main() -> None:
    with (ROOT / "pipeline.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "legacy_stream_started.json").exists() or (ROOT / "PAUSED").exists():
            raise RuntimeError("Repair already attempted or paused")
        save(
            OUT / "legacy_stream_started.json",
            {
                "at": time.time(),
                "repair": "Align original fused LayerNorm and native CUDA on the legacy stream; fixed gates",
            },
        )
        shutil.copy2(ROOT / "export_block.py", OUT / "operations/export_block.repaired.py")
        env = os.environ.copy()
        env.update(
            PYTHONPATH=str(ROOT / "upstream"),
            OMP_NUM_THREADS="8",
            MKL_NUM_THREADS="8",
            OPENBLAS_NUM_THREADS="8",
        )
        status = "failed"
        start = time.monotonic()
        command = [str(ROOT / "env/bin/python"), str(ROOT / "stages.py")]
        try:
            with (OUT / "equivalence_and_timing.log").open("w") as log:
                result = subprocess.run(
                    command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600
                )
            save(
                OUT / "equivalence_and_timing.receipt.json",
                {
                    "argv": command,
                    "seconds": time.monotonic() - start,
                    "exit_code": result.returncode,
                },
            )
            if result.returncode:
                raise RuntimeError("Accepted-prefix continuation failed; all attempts retained")
            status = "completed"
        except Exception as exc:
            save(OUT / "failure.json", {"error": str(exc)})
        finally:
            save(OUT / "pipeline_result.json", {"status": status})
            finalize(status)


if __name__ == "__main__":
    main()
