"""Build the isolated C16 BF16 triangle DSO around byte-preserved C01/C05 source."""

from __future__ import annotations

import argparse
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
DIAGNOSTIC = ROOT.parent / "c05"
NATIVE_REVISION = "65305ff4581d8ce48e159741ff84da24a31ff04d"
CPP_REVISION = "91cd02173fc13bca227ce3a5d749396fd86a508b"
STAGE_SHA256 = "4c317571e9b8d2fd702c70b38ddc10096f69e8a7f07225eaac3b1d665c6e33a0"
PRECISION_SHA256 = "74f5675a21935868fd7abdb200182c790f4cbac357dfc542b3a762964aa5809d"
C05_BUILD_SHA256 = "ea7067e5ec679c4d253e4474da6fd2162719dcf060d41e449c67159cd2f778df"
MAPPER_SHA256 = "106d83521db5d1d4f2f4c44f9e9b1c52ed89d85f6cd56f1e85cc063004a177e0"
SOURCE_TREE_SHA256 = "b0fceca1389ed0f576b0a072e3b2ba43a39a92c44df87a1d27b99d8d2a7a8015"
CPP_HEADERS_SHA256 = "615837b378dc282f05203347ca65eff61260a5e89cdfd63b7a48a77fe0a21858"
DESIGN_SHA256 = "8dce6e4aa320fa3e990460c5e6135957adc9227b4bc8f60b488f3c78a2c2ca30"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes(directory: Path, *, headers_only: bool = False) -> dict[str, str]:
    files = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and ".git" not in path.relative_to(directory).parts
        and (not headers_only or path.suffix in {".h", ".hpp", ".cuh", ".inc"})
    )
    return {path.relative_to(directory).as_posix(): sha(path) for path in files}


def tree_digest(files: dict[str, str]) -> str:
    manifest = "".join(f"{name}\t{digest}\n" for name, digest in sorted(files.items()))
    return hashlib.sha256(manifest.encode()).hexdigest()


def verify_inputs(native_source: Path, cpp_source: Path) -> dict[str, Any]:
    pinned = {
        BASE / "stack_stage.cu": STAGE_SHA256,
        BASE / "export_block.py": MAPPER_SHA256,
        DIAGNOSTIC / "precision_api.cuh": PRECISION_SHA256,
        DIAGNOSTIC / "build.py": C05_BUILD_SHA256,
        ROOT / "DESIGN.md": DESIGN_SHA256,
    }
    for path, expected in pinned.items():
        if sha(path) != expected:
            raise RuntimeError(f"Pinned input changed: {path}")
    native_hashes = source_hashes(native_source)
    cpp_hashes = source_hashes(cpp_source, headers_only=True)
    if len(native_hashes) != 30 or tree_digest(native_hashes) != SOURCE_TREE_SHA256:
        raise RuntimeError("Pinned original 30-file native source tree changed")
    if len(cpp_hashes) != 87 or tree_digest(cpp_hashes) != CPP_HEADERS_SHA256:
        raise RuntimeError("Pinned original 87-header cpp tree changed")
    return {
        "native_revision": NATIVE_REVISION,
        "cpp_revision": CPP_REVISION,
        "stack_stage_sha256": STAGE_SHA256,
        "precision_api_sha256": PRECISION_SHA256,
        "c05_build_sha256": C05_BUILD_SHA256,
        "mapper_sha256": MAPPER_SHA256,
        "design_sha256": DESIGN_SHA256,
        "source_tree_sha256": SOURCE_TREE_SHA256,
        "cpp_headers_sha256": CPP_HEADERS_SHA256,
        "native_source_files": native_hashes,
        "cpp_headers": cpp_hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-only", action="store_true", help="Read hashes only; do not stage/build"
    )
    parser.add_argument("--native-source", type=Path, default=BASE / "native_source/af3/src")
    parser.add_argument("--cpp-source", type=Path, default=BASE / "native_source/cpp")
    args = parser.parse_args()
    baseline = verify_inputs(args.native_source, args.cpp_source)
    candidate_files = [
        ROOT / name for name in ("build.py", "bf16_triangle.cuh", "triangle_api.cuh")
    ]
    candidate_hashes = {path.name: sha(path) for path in candidate_files}
    if args.verify_only:
        print(json.dumps({"verified": True, "baseline": baseline, "candidate": candidate_hashes}))
        return
    if (ROOT / "stack_stage.so").exists() or (ROOT / "build.json").exists():
        raise FileExistsError(
            "Preserve existing C16 build outputs; use a separate cycle for a rebuild"
        )
    cuda_home = Path(os.environ["CUDA_HOME"])
    compiler = os.environ["CXX"]
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{time.time_ns() % 10**9:09d}"
    attempt = ROOT / "build_receipts" / stamp
    attempt.mkdir(parents=True, exist_ok=False)
    overlay = attempt / "native_source"
    shutil.copytree(args.native_source, overlay / "af3/src")
    # Copy, rather than symlink, the exact pinned headers needed by this receipt.
    for relative in baseline["cpp_headers"]:
        destination = overlay / "cpp" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.cpp_source / relative, destination)
    preserved = [BASE / "stack_stage.cu", DIAGNOSTIC / "precision_api.cuh"]
    for path in [*candidate_files, *preserved, ROOT / "DESIGN.md"]:
        shutil.copy2(path, attempt / path.name)
    source = attempt / "stack_bf16_triangle.cu"
    original = (BASE / "stack_stage.cu").read_bytes()
    diagnostic = (DIAGNOSTIC / "precision_api.cuh").read_bytes()
    source.write_bytes(original + b"\n" + diagnostic + b'\n#include "triangle_api.cuh"\n')
    expected_prefix = original + b"\n" + diagnostic
    if not source.read_bytes().startswith(expected_prefix):
        raise RuntimeError("Generated source did not retain the C01/C05 prefix")
    if source_hashes(overlay / "af3/src") != baseline["native_source_files"]:
        raise RuntimeError("Staged native headers differ from the preserved baseline")
    if source_hashes(overlay / "cpp", headers_only=True) != baseline["cpp_headers"]:
        raise RuntimeError("Staged cpp headers differ from the preserved baseline")
    exports = attempt / "exports.map"
    exports.write_text("{ global: native_stack_*; local: *; };\n")
    library = attempt / "stack_stage.so"
    command = [
        str(cuda_home / "bin/nvcc"),
        "-ccbin",
        compiler,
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
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    before = time.monotonic()
    failure: str | None = None
    with (attempt / "compile.log").open("w") as log:
        try:
            done = subprocess.run(
                command,
                cwd=ROOT,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=600,
                check=False,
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
        "environment_overrides": {"CUDA_VISIBLE_DEVICES": ""},
        "source_directories": {"native": str(args.native_source), "cpp": str(args.cpp_source)},
        "failure": failure,
        "baseline": baseline,
        "candidate": candidate_hashes,
        "preserved_prefix_bytes": len(expected_prefix),
        "preserved_prefix_sha256": hashlib.sha256(expected_prefix).hexdigest(),
        "inputs": {
            path.name: sha(path)
            for path in [
                *(attempt / p.name for p in candidate_files),
                *(attempt / p.name for p in preserved),
                attempt / "DESIGN.md",
                source,
                exports,
            ]
        },
    }
    if code == 0:
        receipt["binary_sha256"] = sha(library)
        receipt["binary_bytes"] = library.stat().st_size
        shutil.copy2(library, ROOT / "stack_stage.so")
    (attempt / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    # Failed attempts remain in their receipt directories; a corrected first
    # successful build may proceed without replacing a prior successful artifact.
    if code == 0:
        shutil.copy2(attempt / "build.json", ROOT / "build.json")
    print(json.dumps({"returncode": code, "seconds": receipt["seconds"], "receipt": str(attempt)}))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
