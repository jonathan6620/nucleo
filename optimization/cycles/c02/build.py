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
    for name in ("attention_candidate.cuh", "transition_candidate.cuh"):
        shutil.copy2(ROOT / name, overlay / "af3/src" / name)
        shutil.copy2(ROOT / name, attempt / name)
    config = (
        "#pragma once\ninline bool c02_attention_enabled = false;\n"
        "inline bool c02_transition_enabled = false;\n"
    )
    (overlay / "af3/src/c02_config.cuh").write_text(config)
    flash_path = overlay / "af3/src/flash.cuh"
    original = flash_path.read_text()
    old = "    if (D == 32) flashGridF32<32><<<g, 64, 0, STREAM>>>"
    new = (
        "    if (D == 32 && c02_attention_enabled) {\n"
        "      CK(c02_attention::launch_f32_32(qkvg, bias, stride, mask, out, "
        "n, heads, r0, rows, tr, scale, STREAM));\n"
        "    } else if (D == 32) flashGridF32<32><<<g, 64, 0, STREAM>>>"
    )
    assert original.count(old) == 1
    flash_path.write_text(
        '#include "c02_config.cuh"\n#include "attention_candidate.cuh"\n'
        + original.replace(old, new)
    )
    stage_path = BASE / "stack_stage.cu"
    assert sha(stage_path) == "4c317571e9b8d2fd702c70b38ddc10096f69e8a7f07225eaac3b1d665c6e33a0"
    stage = stage_path.read_text().replace(
        '#include "trunk.cuh"',
        '#include "trunk.cuh"\n#include "transition_candidate.cuh"',
    )
    old_transition = "  transition<T>(z, (size_t)n * n, kPairChannels, 4, b.transition);"
    assert stage.count(old_transition) == 1
    stage = stage.replace(
        old_transition,
        (
            "  if constexpr (std::is_same_v<T, float>) {\n"
            "    if (c02_transition_enabled) "
            "c02transition::run(z, (size_t)n * n, b.transition, true);\n"
            "    else transition<T>(z, (size_t)n * n, kPairChannels, 4, b.transition);\n"
            "  } else transition<T>(z, (size_t)n * n, kPairChannels, 4, b.transition);"
        ),
    )
    stage += "\n" + (ROOT / "candidate_api.cuh").read_text()
    source = attempt / "stack_candidate.cu"
    source.write_text(stage)
    exports = attempt / "exports.map"
    exports.write_text("{ global: native_stack_*; native_attention_probe; local: *; };\n")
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
            str(p.relative_to(ROOT)): sha(p)
            for p in (
                ROOT / "build.py",
                ROOT / "candidate_api.cuh",
                ROOT / "attention_candidate.cuh",
                ROOT / "transition_candidate.cuh",
                source,
                flash_path,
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
