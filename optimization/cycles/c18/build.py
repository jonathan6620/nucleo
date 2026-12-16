"""Build C18 LayerNorm arithmetic repair with frozen C17 observation taps."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
C16 = ROOT.parent / "c16"
C17 = ROOT.parent / "c17"
EVIDENCE = ROOT / "review_inputs/nucleo-cueq-ln-cache-20261216"
EVIDENCE_SHA = "be858facbc4d3e1158a28dc19eabfd82ea6e76189be871e4b1117f459477a8f4"
RESULT_SHA = "6b98bffc2cf3d526c3b0892810f2eea45c918e27b552e0156c9e0752f64dcc06"
C17_PINS = {
    "build.py": "f7f410fe7390d942075d84861e1a21667b184e6bc3e0dfa7ae23956acb5e5163",
    "triangle_taps.cuh": "47abe70c05a73691dcebf6091768aad22e4b74f65e4a7ed0249c84eaa7387a05",
    "observers.py": "dca9ce25053a2918a0b6b1e967c5b9941ffd0f8bde824672597b24a7e33c0173",
    "compare_intermediates.py": "567e8fc2eb744bd1fc337bee932646a1b6c4907e1b73b554bc14ec83ee3ba3d1",
}
C16_PINS = {
    "bf16_triangle.cuh": "6e703105e3f83fd1da8dc24b7bc1d8bb47520bc09628cfeb5c02b799912a3bed",
    "triangle_api.cuh": "b6154b707cd3c856a60ac242d180719d8007442cca758764c50efc0fe0061c9c",
    "build.py": "857544f71c623eb07767b0e41130ef7004e0d069ba9b0ea38bc976a9c2d0552f",
    "compare_triangle.py": "e722780ed216e847e221d8ca080a1fa708a5ccdee09c4b9e8e59acef27b490c6",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_taps(source: str) -> tuple[str, dict[str, str]]:
    """Only add observations; reverse all rewrites and require exact original bytes."""
    start = source.index("__global__ void gatedResidual(")
    stop = source.index("\ninline void project(", start)
    original_kernel = source[start:stop]
    begin = source.index("inline void run(Bf16*")
    end = source.index("\n}  // namespace c16_triangle", begin)
    original_run = source[begin:end]
    kernel_rewrites = (
        ("void gatedResidual(", "void gatedResidualTap("),
        ("size_t row_first, size_t rows)", "size_t row_first, size_t rows, Bf16* update_tap)"),
        ("  z[dst] =", "  update_tap[dst] = update;\n  z[dst] ="),
    )
    run_rewrites = (
        ("inline void run(", "inline void runTapped("),
        (
            '  cudaCheck(cudaPeekAtLastError(), "input normalization launch");',
            '  cudaCheck(cudaPeekAtLastError(), "input normalization launch");\n'
            "  c17_triangle::copy(0, x, 0, rows * kChannels);",
        ),
        (
            "  contract(a, b, t, n, incoming);",
            "  c17_triangle::copy(1, a, 0, rows * kChannels);\n"
            "  c17_triangle::copy(2, b, 0, rows * kChannels);\n"
            "  contract(a, b, t, n, incoming);\n"
            "  c17_triangle::copy(3, t, 0, rows * kChannels);",
        ),
        (
            '    cudaCheck(cudaPeekAtLastError(), "output normalization launch");',
            '    cudaCheck(cudaPeekAtLastError(), "output normalization launch");\n'
            "    c17_triangle::copy(4, y, first * kChannels, "
            "static_cast<size_t>(count) * kChannels);",
        ),
        ("    gatedResidual<<<", "    gatedResidualTap<<<"),
        (
            ">>>(p, g, z, first, count);",
            ">>>(p, g, z, first, count, c17_triangle::state.output[5]);",
        ),
    )

    def rewrite(original: str, changes: tuple[tuple[str, str], ...]) -> str:
        result = original
        for before, after in changes:
            if result.count(before) != 1:
                raise RuntimeError(f"C16 tap anchor changed: {before}")
            result = result.replace(before, after, 1)
        restored = result
        for before, after in reversed(changes):
            if restored.count(after) != 1:
                raise RuntimeError("C17 tap rewrite is not uniquely reversible")
            restored = restored.replace(after, before, 1)
        if restored != original:
            raise RuntimeError("C17 changed arithmetic beyond observation stores/copies")
        return result

    generated = (
        rewrite(original_kernel, kernel_rewrites) + "\n" + rewrite(original_run, run_rewrites)
    )
    return generated, {
        "original_epilogue": hashlib.sha256(original_kernel.encode()).hexdigest(),
        "original_run": hashlib.sha256(original_run.encode()).hexdigest(),
        "generated": hashlib.sha256(generated.encode()).hexdigest(),
    }


def parent_builder() -> Any:
    for name, expected in C17_PINS.items():
        if sha(C17 / name) != expected:
            raise RuntimeError(f"Frozen C17 changed: {name}")
    for name, expected in C16_PINS.items():
        if sha(C16 / name) != expected:
            raise RuntimeError(f"Frozen C16 changed: {name}")
    spec = importlib.util.spec_from_file_location("_c17_build_parent", C16 / "build.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_evidence() -> dict[str, Any]:
    manifest = EVIDENCE / "remote_files.json"
    if sha(manifest) != EVIDENCE_SHA:
        raise RuntimeError("Recovered compilation manifest changed")
    files: dict[str, Any] = json.loads(manifest.read_text())
    for name, row in files.items():
        path = EVIDENCE / name
        if path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
            raise RuntimeError("Recovered CuEq artifact changed: " + name)
    result = C17 / "export_attempt01/n128_intermediates/result.json"
    if sha(result) != RESULT_SHA:
        raise RuntimeError("Parent arithmetic diagnostic changed")
    record = json.loads(result.read_text())
    if record["diagnostic_controls_passed"] is not True or record["equivalent"] is not False:
        raise RuntimeError("Expected the controlled C17 numerical failure")
    return {
        "compilation_manifest_sha256": EVIDENCE_SHA,
        "files": files,
        "parent_diagnostic_sha256": RESULT_SHA,
    }


def repair_header(source: str, replacement: str) -> tuple[str, dict[str, Any]]:
    """Replace only norm128's comment/function span and prove exact reversal."""
    begin = source.index("// CuEq: two centered-variance passes,")
    end = source.index("__device__ __forceinline__ float sigmoid(", begin)
    original = source[begin:end]
    if original.count("__global__ void norm128(") != 1 or not replacement.endswith("\n"):
        raise RuntimeError("LayerNorm replacement span changed")
    patched = source[:begin] + replacement + source[end:]
    if patched[:begin] + original + patched[begin + len(replacement) :] != source:
        raise RuntimeError("LayerNorm replacement is not reversible")
    return patched, {
        "scope": "Only norm128 and its private arithmetic helpers",
        "start_bytes": len(source[:begin].encode()),
        "original_span_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "replacement_sha256": hashlib.sha256(replacement.encode()).hexdigest(),
        "original_header_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "patched_header_sha256": hashlib.sha256(patched.encode()).hexdigest(),
        "exact_reverse_proof": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native-source", type=Path, default=ROOT.parent / "c01/native_source/af3/src"
    )
    parser.add_argument("--cpp-source", type=Path, default=ROOT.parent / "c01/native_source/cpp")
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--stage-only", action="store_true")
    args = parser.parse_args()
    args.native_source, args.cpp_source = args.native_source.resolve(), args.cpp_source.resolve()
    parent = parent_builder()
    baseline = parent.verify_inputs(args.native_source, args.cpp_source)
    evidence = verify_evidence()
    original = (C16 / "bf16_triangle.cuh").read_text()
    patched, norm_proof = repair_header(original, (ROOT / "norm128.cuh").read_text())
    taps, tap_proof = generate_taps(patched)
    if (taps, tap_proof) != generate_taps(original):
        raise RuntimeError("C18 unexpectedly changed the observed run or residual epilogue")
    candidate = {name: sha(ROOT / name) for name in ("build.py", "norm128.cuh")}
    if args.verify_only:
        print(
            json.dumps(
                {
                    "verified": True,
                    "c16": C16_PINS,
                    "candidate": candidate,
                    "tap_proof": tap_proof,
                    "norm_proof": norm_proof,
                    "evidence_manifest_sha256": EVIDENCE_SHA,
                }
            )
        )
        return
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{time.time_ns() % 10**9:09d}"
    output = (args.output or ROOT / "build_receipts" / stamp).resolve()
    output.mkdir(parents=True, exist_ok=False)
    overlay = output / "native_source"
    shutil.copytree(args.native_source, overlay / "af3/src")
    for relative in baseline["cpp_headers"]:
        destination = overlay / "cpp" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.cpp_source / relative, destination)
    for name in candidate:
        shutil.copy2(ROOT / name, output / name)
    for name in ("triangle_api.cuh", "DESIGN.md"):
        shutil.copy2(C16 / name, output / name)
    shutil.copy2(C16 / "build.py", output / "c16_build.py")
    shutil.copy2(C16 / "bf16_triangle.cuh", output / "c16_original_bf16_triangle.cuh")
    shutil.copy2(C17 / "build.py", output / "c17_build.py")
    shutil.copy2(C17 / "triangle_taps.cuh", output / "triangle_taps.cuh")
    shutil.copy2(EVIDENCE / "remote_files.json", output / "review_artifacts.json")
    (output / "bf16_triangle.cuh").write_text(patched)
    for source in (ROOT.parent / "c01/stack_stage.cu", ROOT.parent / "c05/precision_api.cuh"):
        shutil.copy2(source, output / source.name)
    (output / "tap_functions.inc").write_text(taps)
    prefix = (
        (output / "stack_stage.cu").read_bytes()
        + b"\n"
        + (output / "precision_api.cuh").read_bytes()
        + b'\n#include "triangle_api.cuh"\n'
    )
    translation = output / "stack_triangle_taps.cu"
    translation.write_bytes(prefix + b'#include "triangle_taps.cuh"\n')
    exports = output / "exports.map"
    exports.write_text("{ global: native_stack_*; local: *; };\n")
    library = output / "stack_stage.so"
    command: list[str] = []
    status, code, failure = "staged", None, None
    elapsed = 0.0
    if not args.stage_only:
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
            str(translation),
            str(overlay / "af3/src/fp8pair.cu"),
            "-Xlinker=--no-undefined",
            "-Xlinker=--version-script=" + str(exports),
            "-lcublas",
            "-lcublasLt",
            "-ldl",
            "-o",
            str(library),
        ]
        started = time.monotonic()
        with (output / "compile.log").open("x") as log:
            try:
                completed = subprocess.run(
                    command,
                    cwd=output,
                    env=os.environ | {"CUDA_VISIBLE_DEVICES": ""},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=600,
                )
                code = completed.returncode
            except (subprocess.TimeoutExpired, OSError) as error:
                code, failure = 124, str(error)
        elapsed = time.monotonic() - started
        status = "compiled" if code == 0 else "failed"
    record = {
        "schema": "nucleo_c18_triangle_norm_build_v1",
        "status": status,
        "exit_code": code,
        "failure": failure,
        "seconds": elapsed,
        "gpu_execution": False,
        "environment_overrides": {"CUDA_VISIBLE_DEVICES": ""},
        "command": command,
        "cwd": str(output),
        "baseline": baseline,
        "c16": C16_PINS,
        "c17": C17_PINS,
        "evidence": evidence,
        "norm_proof": norm_proof,
        "candidate": candidate,
        "tap_proof": tap_proof,
        "preserved_c16_prefix_bytes": len(prefix),
        "preserved_c16_prefix_sha256": hashlib.sha256(prefix).hexdigest(),
        "inputs": {
            p.name: sha(p) for p in output.iterdir() if p.is_file() and p.name != "build.json"
        },
        "binary_sha256": sha(library) if status == "compiled" else None,
        "binary_bytes": library.stat().st_size if status == "compiled" else None,
    }
    (output / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    print(
        json.dumps(
            {"status": status, "output": str(output), "build_sha256": sha(output / "build.json")}
        )
    )
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
