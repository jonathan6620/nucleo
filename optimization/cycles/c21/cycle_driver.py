"""One bounded serial Dell controller; dependent combinations require parity."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main() -> int:
    with (ROOT.parents[1] / "dell_xps/gpu_cycle.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (ROOT / "PAUSED").exists(), "Cycle paused"
        assert not (ROOT.parents[1] / "PAUSED").exists(), "Study paused"
        manifest = json.loads((ROOT / "manifest.json").read_text())
        for name, expected in manifest["files"].items():
            assert sha(ROOT / name) == expected, f"Input/source changed: {name}"
        output = ROOT / manifest["output"]
        output.mkdir(exist_ok=False)
        operations = output / "operations"
        operations.mkdir()
        for name in manifest["files"]:
            source = ROOT / name
            if source.parent == ROOT and source.suffix in {".py", ".cu", ".cuh", ".json"}:
                shutil.copy2(source, operations / source.name)
        shutil.copy2(ROOT / "manifest.json", operations / "manifest.json")
        save(
            output / "started.json",
            {
                "at": time.time(),
                "pid": os.getpid(),
                "manifest_sha256": sha(ROOT / "manifest.json"),
            },
        )
        start = time.monotonic()
        results: list[dict[str, Any]] = []
        eligibility: dict[str, bool] = {}
        for cell in manifest["cells"]:
            name = cell["id"]
            blocked = [dep for dep in cell.get("requires", []) if not eligibility.get(dep, False)]
            if (
                blocked
                or (ROOT / "PAUSED").exists()
                or (ROOT.parents[1] / "PAUSED").exists()
                or time.monotonic() - start > manifest["max_seconds"]
            ):
                results.append(
                    {
                        "id": name,
                        "status": "undispatched",
                        "blocked_by": blocked or ["Pause/deadline"],
                    }
                )
                eligibility[name] = False
                save(output / "progress.json", results)
                continue
            argv = [
                sys.executable,
                str(ROOT / cell["script"]),
                *cell.get("arguments", []),
                "--output",
                str(output / name),
            ]
            before = time.monotonic()
            with (output / (name + ".log")).open("w") as log:
                try:
                    done = subprocess.run(
                        argv,
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=manifest["cell_timeout_seconds"],
                        check=False,
                    )
                    code = done.returncode
                except subprocess.TimeoutExpired:
                    code = 124
            path = output / name / "result.json"
            data = json.loads(path.read_text()) if path.exists() else {}
            row = {
                "id": name,
                "argv": argv,
                "exit_code": code,
                "seconds": time.monotonic() - before,
                "status": "completed"
                if data.get("status") in {"passed", "completed"}
                else data.get("status", "failed"),
                "equivalent": data.get("equivalent", False),
                "diagnostic_controls_passed": data.get("diagnostic_controls_passed", False),
                "error": data.get("error"),
            }
            eligibility[name] = (
                code == 0 and row["status"] == "completed" and row["diagnostic_controls_passed"]
            )
            results.append(row)
            save(output / "progress.json", results)
        completed = sum(eligibility.values())
        save(
            output / "summary.json",
            {"completed": completed, "expected": len(results), "cells": results},
        )
        save(
            output / "terminal.json",
            {
                "status": "completed" if completed == len(results) else "partial",
                "files": {
                    str(p.relative_to(output)): {"sha256": sha(p), "bytes": p.stat().st_size}
                    for p in output.rglob("*")
                    if p.is_file()
                },
            },
        )
        print(json.dumps({"completed": completed, "expected": len(results), "output": str(output)}))
        return 0 if completed == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
