"""Build C05's diagnostic ABI without modifying the pinned native baseline."""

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
NATIVE_REVISION = "65305ff4581d8ce48e159741ff84da24a31ff04d"
CPP_REVISION = "91cd02173fc13bca227ce3a5d749396fd86a508b"
STAGE_SHA256 = "4c317571e9b8d2fd702c70b38ddc10096f69e8a7f07225eaac3b1d665c6e33a0"
SOURCE_TREE_SHA256 = "b0fceca1389ed0f576b0a072e3b2ba43a39a92c44df87a1d27b99d8d2a7a8015"
CPP_HEADERS_SHA256 = "615837b378dc282f05203347ca65eff61260a5e89cdfd63b7a48a77fe0a21858"
STAGE_CALLS = (
    "triangle<T>(z, mask, n, kPairChannels, b.outgoing, true, false);",
    "triangle<T>(z, mask, n, kPairChannels, b.incoming, false, false);",
    "gridAttention<T>(z, mask, n, kPairChannels, 4, 32, b.attention1, false, false);",
    "gridAttention<T>(z, mask, n, kPairChannels, 4, 32, b.attention2, true, true);",
    "transition<T>(z, (size_t)n * n, kPairChannels, 4, b.transition);",
    "singleTrack<T>(s, z, seq, n, kPairChannels, kSingleChannels, b.prefix);",
)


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


def main() -> None:
    stage_path = BASE / "stack_stage.cu"
    native_source = BASE / "native_source/af3/src"
    cpp_source = BASE / "native_source/cpp"
    native_hashes = source_hashes(native_source)
    cpp_hashes = source_hashes(cpp_source, headers_only=True)
    if sha(stage_path) != STAGE_SHA256:
        raise RuntimeError("Immutable C01 baseline stack source changed")
    if tree_digest(native_hashes) != SOURCE_TREE_SHA256 or len(native_hashes) != 30:
        raise RuntimeError("Pinned native source tree changed; expected original 30 files")
    if tree_digest(cpp_hashes) != CPP_HEADERS_SHA256 or len(cpp_hashes) != 87:
        raise RuntimeError("Pinned cpp header tree changed; expected original 87 headers")
    baseline = stage_path.read_text()
    precision_path = ROOT / "precision_api.cuh"
    precision = precision_path.read_text()
    for call in STAGE_CALLS:
        if baseline.count(call) != 1 or precision.count(call) != 1:
            raise RuntimeError(f"Diagnostic stage must match the baseline statement: {call}")

    attempt = ROOT / "build_receipts" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    attempt.mkdir(parents=True, exist_ok=False)
    overlay = attempt / "native_source"
    # No native headers are patched; no C03 candidate or C04 attention is added.
    shutil.copytree(native_source, overlay / "af3/src")
    os.symlink(cpp_source, overlay / "cpp", target_is_directory=True)
    for path in (ROOT / "build.py", precision_path, stage_path):
        shutil.copy2(path, attempt / path.name)
    source = attempt / "stack_diagnostic.cu"
    source.write_text(baseline + "\n" + precision)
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
        "baseline": {
            "native_revision": NATIVE_REVISION,
            "cpp_revision": CPP_REVISION,
            "stack_stage_sha256": STAGE_SHA256,
            "source_tree_sha256": SOURCE_TREE_SHA256,
            "cpp_headers_sha256": CPP_HEADERS_SHA256,
            "native_source_files": native_hashes,
            "cpp_headers": cpp_hashes,
        },
        "inputs": {
            os.path.relpath(path, ROOT): sha(path)
            for path in (ROOT / "build.py", precision_path, stage_path, source, exports)
        },
    }
    if code == 0:
        receipt["binary_sha256"] = sha(library)
        receipt["binary_bytes"] = library.stat().st_size
        shutil.copy2(library, ROOT / "stack_stage.so")
    (attempt / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    shutil.copy2(attempt / "build.json", ROOT / "build.json")
    print(json.dumps({"returncode": code, "seconds": receipt["seconds"], "receipt": str(attempt)}))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
