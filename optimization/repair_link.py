"""Bounded link repair; reuse the verified activation and preserve attempt one."""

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
        if (OUT / "repair_started.json").exists() or (ROOT / "PAUSED").exists():
            raise RuntimeError("Repair already started or job paused")
        assert (OUT / "attempt1/terminal.json").exists()
        assert (OUT / "capture.pt").is_file()
        save(
            OUT / "repair_started.json",
            {
                "at": time.time(),
                "reason": "Link the upstream fp8pair.cu translation unit; FP8 remains disabled.",
            },
        )
        status = "failed"
        env = os.environ.copy()
        env.update(PYTHONPATH=str(ROOT / "upstream"), OMP_NUM_THREADS="8",
                   MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8")
        flags = [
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
            "-lcublas",
            "-lcublasLt",
            "-ldl",
            "-Xlinker=--no-undefined",
            "-o",
            str(ROOT / "native_stage.so"),
        ]
        try:
            for name, command in [
                ("repair_compile", flags),
                ("equivalence_and_timing", [str(ROOT / "env/bin/python"), str(ROOT / "stages.py")]),
            ]:
                start = time.monotonic()
                with (OUT / (name + ".log")).open("w") as log:
                    p = subprocess.run(
                        command,
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=900,
                    )
                save(
                    OUT / (name + ".receipt.json"),
                    {
                        "argv": command,
                        "exit_code": p.returncode,
                        "seconds": time.monotonic() - start,
                    },
                )
                if p.returncode:
                    raise RuntimeError(name + " failed; original attempt retained")
                if name == "repair_compile":
                    subprocess.run([str(ROOT / "env/bin/python"), "-c",
                                    "import ctypes; ctypes.CDLL('./native_stage.so')"],
                                   cwd=ROOT, env=env, check=True)
                    shutil.move(
                        str(OUT / "operations/native_stage.so"),
                        str(OUT / "attempt1/native_stage.so"),
                    )
                    shutil.copy2(ROOT / "native_stage.so", OUT / "operations/native_stage.so")
                    for f in ["fp8pair.cu", "fp8kern.cuh", "fp8pair.h"]:
                        shutil.copy2(ROOT / "native_source/af3/src" / f, OUT / "operations" / f)
            status = "completed"
        except Exception as exc:
            save(OUT / "failure.json", {"error": str(exc)})
        finally:
            save(OUT / "pipeline_result.json", {"status": status})
            finalize(status)


if __name__ == "__main__":
    main()
