"""Bounded serial GPU controller. Immutable attempts; failures retained."""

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
    lock = (ROOT.parents[1] / "dell_xps/gpu_cycle.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not (ROOT / "PAUSED").exists(), "Cycle paused"
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        assert sha(ROOT / name) == expected, f"Source/input changed: {name}"
    output = ROOT / manifest["output"]
    output.mkdir(exist_ok=False)
    operations = output / "operations"
    operations.mkdir()
    for name in manifest["files"]:
        source = ROOT / name
        if source.parent == ROOT and source.suffix in {
            ".py",
            ".cu",
            ".sh",
            ".toml",
            ".lock",
            ".json",
        }:
            shutil.copy2(source, operations / source.name)
    shutil.copy2(ROOT / "manifest.json", operations / "manifest.json")
    save(
        output / "started.json",
        {"pid": os.getpid(), "at": time.time(), "manifest_sha256": sha(ROOT / "manifest.json")},
    )
    results = []
    start = time.monotonic()
    common_blocker: str | None = None
    for cell in manifest["cells"]:
        if common_blocker is not None:
            results.append({"cell": cell, "status": "undispatched", "reason": common_blocker})
            continue
        if (ROOT / "PAUSED").exists() or time.monotonic() - start > manifest["max_seconds"]:
            results.append({"cell": cell, "status": "undispatched", "reason": "Pause or deadline"})
            continue
        name = f"n{cell['tokens']}_d{cell['depth']}"
        argv = [
            sys.executable,
            str(ROOT / "evaluate.py"),
            "--tokens",
            str(cell["tokens"]),
            "--depth",
            str(cell["depth"]),
            "--output",
            str(output / name),
        ]
        before = time.monotonic()
        with (output / (name + ".log")).open("w") as log:
            try:
                completed = subprocess.run(
                    argv,
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=manifest["cell_timeout_seconds"],
                    check=False,
                )
                code = completed.returncode
            except subprocess.TimeoutExpired:
                code = 124
        result_path = output / name / "result.json"
        case = json.loads(result_path.read_text()) if result_path.exists() else {}
        row = {
            "cell": cell,
            "argv": argv,
            "exit_code": code,
            "seconds": time.monotonic() - before,
            "status": case.get("status", "failed"),
            "error": case.get("error"),
        }
        results.append(row)
        if "Fused reference unavailable" in str(row.get("error", "")):
            common_blocker = "Shared reference build failure; repair before remaining cases"
        save(output / "progress.json", results)
    completed_count = sum(row["status"] == "completed" and row["exit_code"] == 0 for row in results)
    save(
        output / "summary.json",
        {"completed": completed_count, "expected": len(manifest["cells"]), "cells": results},
    )
    save(
        output / "terminal.json",
        {
            "status": "completed" if completed_count == len(results) else "partial",
            "files": {
                str(p.relative_to(output)): {"sha256": sha(p), "bytes": p.stat().st_size}
                for p in output.rglob("*")
                if p.is_file()
            },
        },
    )
    print(
        json.dumps({"completed": completed_count, "expected": len(results), "output": str(output)})
    )
    return 0 if completed_count == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
