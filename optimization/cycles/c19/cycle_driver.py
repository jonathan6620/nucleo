"""One bounded serial Dell controller; dependent combinations require parity."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import FrameType
from typing import Any

ROOT = Path(__file__).resolve().parent


def bounded_worker(argv: list[str], log: Any, seconds: float) -> tuple[int, dict[str, Any]]:
    # This external sampler covers original-runner construction as well as forward.
    # It executes no Torch import or CUDA operation, and is only used for capture.
    import pynvml

    child: subprocess.Popen[bytes] | None = None
    pynvml.nvmlInit()
    try:
        assert pynvml.nvmlDeviceGetCount() == 1, "Single-GPU controller required"
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        assert not pynvml.nvmlDeviceGetComputeRunningProcesses(handle), "GPU occupied"
        initial = int(pynvml.nvmlDeviceGetMemoryInfo(handle).free)
        assert initial >= 3 * (1 << 30), "Insufficient initialization headroom"
        child = subprocess.Popen(
            argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        start = time.monotonic()
        minimum, samples, failure = initial, 0, None
        while child.poll() is None:
            free = int(pynvml.nvmlDeviceGetMemoryInfo(handle).free)
            minimum = min(minimum, free)
            samples += 1
            foreign = [
                int(x.pid)
                for x in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                if x.pid != child.pid
            ]
            if free < (1 << 30):
                failure = "GPU free memory below 1GiB"
            elif foreign:
                failure = "Foreign compute process: " + str(foreign)
            elif (ROOT.parents[1] / "PAUSED").exists() or (ROOT / "PAUSED").exists():
                failure = "Pause requested"
            elif time.monotonic() - start > seconds:
                failure = "Worker timeout"
            if failure:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=10)
                except ProcessLookupError:
                    child.wait(timeout=10)
                break
            time.sleep(0.25)
        code = child.wait()
        return (code if failure is None else 124), {
            "initial_free_bytes": initial,
            "minimum_sampled_free_bytes": minimum,
            "samples": samples,
            "interval_seconds": 0.25,
            "failure": failure,
            "scope": "Initialization and untimed capture; sampled, not continuous proof",
        }
    finally:
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
            except ProcessLookupError:
                child.wait(timeout=10)
        pynvml.nvmlShutdown()


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def interrupted(signum: int, _frame: FrameType | None) -> None:
    raise InterruptedError(f"Controller received signal {signum}")


def main() -> int:
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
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
                    code, external_guard = bounded_worker(
                        argv, log, manifest["cell_timeout_seconds"]
                    )
                except Exception as exc:
                    code, external_guard = 1, {"failure": type(exc).__name__ + ": " + str(exc)}
            path = output / name / "result.json"
            data = json.loads(path.read_text()) if path.exists() else {}
            row = {
                "id": name,
                "argv": argv,
                "exit_code": code,
                "seconds": time.monotonic() - before,
                "status": "completed"
                if data.get("status") in {"captured"}
                else data.get("status", "failed"),
                "equivalent": data.get("equivalent", False),
                "external_guard": external_guard,
                "recycles_executed": data.get("recycles_executed"),
                "error": data.get("error"),
            }
            eligibility[name] = (
                code == 0 and row["status"] == "completed" and row["recycles_executed"] == 10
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
