"""Budget-bounded replay of the recovered activation on the legacy stream."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time

from pipeline import OUT, ROOT, finalize, save, sha


def main() -> None:
    if sys.argv[1] == "launch":
        if (OUT / "launch.json").exists():
            raise RuntimeError("Already launched")
        OUT.mkdir(exist_ok=True)
        proc = subprocess.Popen(
            [sys.executable, __file__, "worker"],
            stdin=subprocess.DEVNULL,
            stdout=open(OUT / "driver.log", "w"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        save(OUT / "launch.json", {"pid": proc.pid})
        print(json.dumps({"pid": proc.pid}))
        return
    with (ROOT / "replay.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = "failed"
        try:
            m = json.loads((ROOT / "manifest.json").read_text())
            for name, digest in m["inputs"].items():
                if sha(ROOT / name) != digest:
                    raise RuntimeError("Input hash mismatch: " + name)
            (OUT / "operations").mkdir(exist_ok=True)
            for p in ROOT.iterdir():
                if p.suffix in (".py", ".sh", ".json"):
                    shutil.copy2(p, OUT / "operations" / p.name)
            env = os.environ.copy()
            env.update(
                PYTHONPATH=str(ROOT / "upstream"),
                OMP_NUM_THREADS="8",
                MKL_NUM_THREADS="8",
                OPENBLAS_NUM_THREADS="8",
            )
            for name, cmd, bound in [
                ("setup", ["bash", "bootstrap.sh"], 180),
                (
                    "equivalence_and_timing",
                    [str(ROOT / "env/bin/python"), str(ROOT / "stages.py")],
                    150,
                ),
            ]:
                start = time.monotonic()
                with (OUT / (name + ".log")).open("w") as log:
                    proc = subprocess.run(
                        cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=bound
                    )
                save(
                    OUT / (name + ".receipt.json"),
                    {
                        "argv": cmd,
                        "seconds": time.monotonic() - start,
                        "exit_code": proc.returncode,
                    },
                )
                if proc.returncode:
                    raise RuntimeError(name + " failed")
            status = "completed"
        except Exception as exc:
            save(OUT / "failure.json", {"error": str(exc)})
        finally:
            save(OUT / "pipeline_result.json", {"status": status})
            finalize(status)


if __name__ == "__main__":
    main()
