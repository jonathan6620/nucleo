"""Build the C04 attention-only overlay against immutable C01 native sources."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "c01"
STAGE_SHA256 = "4c317571e9b8d2fd702c70b38ddc10096f69e8a7f07225eaac3b1d665c6e33a0"
FLASH_SHA256 = "d3637ae4c5e7de874bbd8b4f79b99ca936fc65ed6cba1fc638ac5e4deddda9e4"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"Pinned source marker is not unique: {label}")
    return text.replace(old, new, 1)


def main() -> None:
    stage_path = BASE / "stack_stage.cu"
    baseline_flash = BASE / "native_source/af3/src/flash.cuh"
    for path, expected in ((stage_path, STAGE_SHA256), (baseline_flash, FLASH_SHA256)):
        if sha(path) != expected:
            raise RuntimeError(f"Immutable baseline source changed: {path}")
    attempt = ROOT / "build_receipts" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    attempt.mkdir(parents=True, exist_ok=False)
    overlay = attempt / "native_source"
    shutil.copytree(BASE / "native_source/af3/src", overlay / "af3/src")
    os.symlink(BASE / "native_source/cpp", overlay / "cpp", target_is_directory=True)
    for name in ("attention_candidate.cuh", "adapter.cuh"):
        shutil.copy2(ROOT / name, overlay / "af3/src" / name)
        shutil.copy2(ROOT / name, attempt / name)
    shutil.copy2(ROOT / "candidate_api.cuh", attempt / "candidate_api.cuh")
    shutil.copy2(ROOT / "build.py", attempt / "build.py")
    flash_path = overlay / "af3/src/flash.cuh"
    original = flash_path.read_text()
    old = "    if (D == 32) flashGridF32<32><<<g, 64, 0, STREAM>>>"
    new = (
        "    if (D == 32 && c04_adapter::enabled) {\n"
        "      c04_adapter::run(qkvg, bias, stride, mask, out, "
        "n, heads, r0, rows, tr, scale, STREAM);\n"
        "    } else if (D == 32) flashGridF32<32><<<g, 64, 0, STREAM>>>"
    )
    modified = replace_once(original, old, new, "D32 FP32 dispatch")
    modified = replace_once(
        modified,
        '#include "common.cuh"',
        '#include "common.cuh"\n#include "adapter.cuh"',
        "common include",
    )
    flash_path.write_text(modified)
    # Append API only: no C01 stage body, transition or triangle dispatch edits.
    stage = stage_path.read_text() + "\n" + (ROOT / "candidate_api.cuh").read_text()
    source = attempt / "stack_candidate.cu"
    source.write_text(stage)
    exports = attempt / "exports.map"
    exports.write_text("{ global: native_stack_*; native_attention_*; local: *; };\n")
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
    failure: str | None = None
    with (attempt / "compile.log").open("w") as log:
        try:
            done = subprocess.run(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=600, check=False
            )
            code = done.returncode
        except subprocess.TimeoutExpired:
            code, failure = 124, "CUDA compilation exceeded 600 seconds"
        except OSError as exc:
            code, failure = 127, f"{type(exc).__name__}: {exc}"
    receipt: dict[str, Any] = {
        "command": command,
        "cwd": str(ROOT),
        "exit_code": code,
        "seconds": time.monotonic() - before,
        "gpu_execution": False,
        "failure": failure,
        "baseline_pins": {"stack_stage.cu": STAGE_SHA256, "flash.cuh": FLASH_SHA256},
        "inputs": {
            os.path.relpath(p, ROOT): sha(p)
            for p in (
                ROOT / "build.py",
                ROOT / "candidate_api.cuh",
                ROOT / "attention_candidate.cuh",
                ROOT / "adapter.cuh",
                source,
                flash_path,
                stage_path,
            )
        },
    }
    if code == 0:
        receipt["binary_sha256"] = sha(library)
        receipt["binary_bytes"] = library.stat().st_size
        shutil.copy2(library, ROOT / "stack_stage.so")
    (attempt / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    shutil.copy2(attempt / "build.json", ROOT / "build.json")
    print(
        json.dumps(
            {"returncode": code, "seconds": receipt["seconds"], "receipt": str(attempt)}
        )
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
