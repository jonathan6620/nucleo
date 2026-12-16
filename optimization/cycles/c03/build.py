"""Build an isolated native candidate overlay; retain source and build receipts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "c01"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    attempt = ROOT / "build_receipts" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    attempt.mkdir(parents=True, exist_ok=False)
    overlay = attempt / "native_source"
    shutil.copytree(BASE / "native_source/af3/src", overlay / "af3/src")
    os.symlink(BASE / "native_source/cpp", overlay / "cpp", target_is_directory=True)
    name = "triangle_candidate.cuh"
    shutil.copy2(ROOT / name, overlay / "af3/src" / name)
    shutil.copy2(ROOT / name, attempt / name)
    stage_path = BASE / "stack_stage.cu"
    assert sha(stage_path) == "4c317571e9b8d2fd702c70b38ddc10096f69e8a7f07225eaac3b1d665c6e33a0"
    stage = stage_path.read_text().replace(
        '#include "trunk.cuh"',
        '#include "trunk.cuh"\n#include "triangle_candidate.cuh"\n'
        "inline bool c03_triangle_enabled = false;",
    )
    for direction, outgoing in (("outgoing", "true"), ("incoming", "false")):
        original = f"  triangle<T>(z, mask, n, kPairChannels, b.{direction}, {outgoing}, false);"
        assert stage.count(original) == 1
        replacement = (
            "  if constexpr (std::is_same_v<T, float>) {\n"
            "    if (c03_triangle_enabled) "
            f"c03triangle::run(z, mask, n, b.{direction}, {outgoing}, false, true);\n"
            f"    else triangle<T>(z, mask, n, kPairChannels, b.{direction}, {outgoing}, false);\n"
            f"  }} else triangle<T>(z, mask, n, kPairChannels, b.{direction}, {outgoing}, false);"
        )
        stage = stage.replace(original, replacement)
    stage += "\n" + (ROOT / "candidate_api.cuh").read_text()
    source = attempt / "stack_candidate.cu"
    source.write_text(stage)
    exports = attempt / "exports.map"
    exports.write_text("{ global: native_stack_*; local: *; };\n")
    library = attempt / "stack_stage.so"
    command = [
        str(Path(os.environ["CUDA_HOME"]) / "bin/nvcc"),
        "-ccbin",
        os.environ["CXX"],
        "-O1",
        "-std=c++17",
        "-gencode=arch=compute_89,code=sm_89",
        "--default-stream",
        "per-thread",
        "-Xcompiler=-fPIC,-fvisibility=hidden,-fvisibility-inlines-hidden",
        "--shared",
        "-I" + str(overlay / "af3/src"),
        str(source),
        str(overlay / "af3/src/fp8pair.cu"),
        "-Xlinker=--no-undefined",
        "-Xlinker=--version-script=" + str(exports),
        "-lcublas",
        "-lcublasLt",
        "-ldl",
        "-o",
        str(library),
    ]
    before = time.monotonic()
    with (attempt / "compile.log").open("w") as log:
        done = subprocess.run(
            command, stdout=log, stderr=subprocess.STDOUT, timeout=600, check=False
        )
    receipt = {
        "command": command,
        "cwd": str(ROOT),
        "exit_code": done.returncode,
        "seconds": time.monotonic() - before,
        "gpu_execution": False,
        "inputs": {
            os.path.relpath(p, ROOT): sha(p)
            for p in (
                ROOT / "build.py",
                ROOT / "candidate_api.cuh",
                ROOT / "triangle_candidate.cuh",
                source,
                stage_path,
            )
        },
    }
    if done.returncode == 0:
        receipt["binary_sha256"] = sha(library)
        receipt["binary_bytes"] = library.stat().st_size
        shutil.copy2(library, ROOT / "stack_stage.so")
    (attempt / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    shutil.copy2(attempt / "build.json", ROOT / "build.json")
    print(
        json.dumps(
            {"returncode": done.returncode, "seconds": receipt["seconds"], "receipt": str(attempt)}
        )
    )
    raise SystemExit(done.returncode)


if __name__ == "__main__":
    main()
