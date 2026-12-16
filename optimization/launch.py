"""Detached, bounded worker; preserve bootstrap failures for supervisor recovery."""

from __future__ import annotations

import fcntl
import json
import subprocess
import sys
from pathlib import Path

from pipeline import OUT, ROOT, finalize, save


def main() -> None:
    if sys.argv[1] == "launch":
        if (OUT / "launch.json").exists():
            raise RuntimeError("Launch already recorded; inspect rather than duplicating it")
        OUT.mkdir(exist_ok=True)
        p = subprocess.Popen(
            [sys.executable, str(Path(__file__)), "worker"],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        save(OUT / "launch.json", {"pid": p.pid})
        print(json.dumps({"launched": True, "pid": p.pid}))
        return
    with (ROOT / "launch.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "terminal.json").exists() or (ROOT / "PAUSED").exists():
            return
        status = "failed"
        try:
            with (OUT / "bootstrap.log").open("w") as log:
                result = subprocess.run(
                    ["bash", "bootstrap.sh"],
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=2100,
                )
            if result.returncode == 0 and (OUT / "pipeline_result.json").exists():
                status = json.loads((OUT / "pipeline_result.json").read_text())["status"]
            else:
                save(OUT / "bootstrap_failure.json", {"exit_code": result.returncode})
        except Exception as exc:
            save(OUT / "bootstrap_failure.json", {"error": str(exc)})
        finalize(status)


if __name__ == "__main__":
    main()
