"""Bounded stage driver. Terminal failures are recovered, never silently retried."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "export"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def complete() -> bool:
    p = OUT / "terminal.json"
    if not p.exists():
        return False
    d = json.loads(p.read_text())
    return all((OUT / k).is_file() and sha(OUT / k) == v for k, v in d["files"].items())


def run() -> None:
    lock = (ROOT / "pipeline.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if complete() or (ROOT / "PAUSED").exists():
        return
    if (OUT / "started.json").exists():
        raise RuntimeError("Previous attempt exists: diagnose instead of overwriting")
    OUT.mkdir(exist_ok=True)
    save(OUT / "started.json", {"pid": os.getpid(), "at": time.time()})
    status = "completed"
    try:
        m = json.loads((ROOT / "manifest.json").read_text())
        for name, digest in m["inputs"].items():
            if sha(ROOT / name) != digest:
                raise RuntimeError("Input hash differs: " + name)
        env = os.environ.copy()
        env.update(
            PYTHONPATH=str(ROOT / "upstream"),
            NUCLEO_UPSTREAM=str(ROOT / "upstream"),
            NUCLEO_BENCH_OUTPUT=str(OUT / "capture_log"),
            NUCLEO_BENCH_JOBS=str(ROOT / "jobs.json"),
        )
        save(
            ROOT / "jobs.json",
            [
                {
                    "id": "A101",
                    "seed": 101,
                    "input": str(ROOT / "inputs/toggle117_cp11_plus1A_unforced.json"),
                }
            ],
        )
        stages = [
            (
                "compile",
                [
                    "/usr/local/cuda/bin/nvcc",
                    "-O1",
                    "-std=c++17",
                    "--shared",
                    "-Xcompiler=-fPIC",
                    "--default-stream",
                    "per-thread",
                    "-arch=sm_80",
                    "-DLF_SM_SMEM=167936",
                    "-I" + str(ROOT / "native_source/af3/src"),
                    str(ROOT / "native_stage.cu"),
                    str(ROOT / "native_source/af3/src/fp8pair.cu"),
                    "-Xlinker=--no-undefined",
                    "-lcublas",
                    "-lcublasLt",
                    "-ldl",
                    "-o",
                    str(ROOT / "native_stage.so"),
                ],
                ROOT,
            ),
            (
                "capture",
                [
                    str(ROOT / "env/bin/python"),
                    str(ROOT / "capture.py"),
                    "--use_wandb",
                    "False",
                    "--input_json_path",
                    str(ROOT / "inputs/toggle117_cp11_plus1A_unforced.json"),
                    "--dump_dir",
                    str(OUT / "capture_log"),
                    "--load_checkpoint_dir",
                    "release_data/checkpoints",
                    "--model_name",
                    "nucleo_post_casp",
                    "--seeds",
                    "101",
                    "--sample_diffusion.N_sample",
                    "1",
                    "--data.template.enable_3D",
                    "True",
                ],
                ROOT / "upstream",
            ),
            (
                "equivalence_and_timing",
                [str(ROOT / "env/bin/python"), str(ROOT / "stages.py")],
                ROOT,
            ),
        ]
        for name, command, cwd in stages:
            start = time.perf_counter()
            with (OUT / (name + ".log")).open("w") as log:
                result = subprocess.run(
                    command,
                    cwd=cwd,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=900,
                )
            save(
                OUT / (name + ".receipt.json"),
                {
                    "argv": command,
                    "cwd": str(cwd),
                    "exit_code": result.returncode,
                    "seconds": time.perf_counter() - start,
                },
            )
            if result.returncode:
                raise RuntimeError(f"{name} failed; retained log and receipt")
    except Exception as error:
        status = "failed"
        save(OUT / "failure.json", {"error": str(error)})
    finally:
        save(OUT / "pipeline_result.json", {"status": status})


def finalize(status: str) -> None:
    for path in OUT.rglob("*"):
        if path.is_symlink():
            raise RuntimeError("Unexpected archive symlink")
    save(
        OUT / "terminal.json",
        {
            "status": status,
            "files": {
                str(p.relative_to(OUT)): sha(p)
                for p in OUT.rglob("*")
                if p.is_file() and p != OUT / "terminal.json"
            },
        },
    )


if __name__ == "__main__":
    if sys.argv[1] == "complete":
        sys.exit(0 if complete() else 1)
    run()
