"""Build C06's three BF16 residual-update rounding interventions in a new DSO."""

from __future__ import annotations

import difflib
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
SOURCE_TREE_SHA256 = "b0fceca1389ed0f576b0a072e3b2ba43a39a92c44df87a1d27b99d8d2a7a8015"
CPP_HEADERS_SHA256 = "615837b378dc282f05203347ca65eff61260a5e89cdfd63b7a48a77fe0a21858"
PRECISION_API_SHA256 = "74f5675a21935868fd7abdb200182c790f4cbac357dfc542b3a762964aa5809d"
PATCH_INPUT_SHA256 = {
    "fused256.cuh": "7a696e8133efbf38a149f6775cfe80543c33b308e5b2ad71eaca6028ac16a544",
    "fusedtriangle.cuh": "d07869dfa64a38733781e6deb95f29fb3c003ef2b0b854ae405f8547c309e1a5",
    "fusedtransition.cuh": "86fcc4cf396aad3939407a74f120e9b492047445cfa7616f62423a145e065520",
}
PATCH_OUTPUT_SHA256 = {
    "fused256.cuh": "568c0c96682b7f9df8851caaa3dac2dabeb54c4c3d830a973789d7840a989f19",
    "fusedtriangle.cuh": "30c7e556c48f561777146bd45ecbbd6c19e771396e789afc399070b4ca573bae",
    "fusedtransition.cuh": "386fe14172fa1262a32daac653048111d40952768cf45a45f73754a62607f2b7",
}
PATCHED_TREE_SHA256 = "b0ae4eecb859fc7555d561457d6397a663e294ba9135bebf96cdcd6b856403aa"
STAGE_CALLS = (
    "triangle<T>(z, mask, n, kPairChannels, b.outgoing, true, false);",
    "triangle<T>(z, mask, n, kPairChannels, b.incoming, false, false);",
    "gridAttention<T>(z, mask, n, kPairChannels, 4, 32, b.attention1, false, false);",
    "gridAttention<T>(z, mask, n, kPairChannels, 4, 32, b.attention2, true, true);",
    "transition<T>(z, (size_t)n * n, kPairChannels, 4, b.transition);",
    "singleTrack<T>(s, z, seq, n, kPairChannels, kSingleChannels, b.prefix);",
)

# Exact original text, scoped by the final store address or MT==1 residual
# source. Each anchor must occur exactly once in its pinned source file.
TRIANGLE_ADD = (
    "      v.x += o.x * sigmH(g01.x); v.y += o.y * sigmH(g01.y);"
    " v.z += o.z * sigmH(g23.x); v.w += o.w * sigmH(g23.y);\n"
)
TRIANGLE_STORE = "      pairSt4<PT>(pair, pr * C + c, v);\n"
GRID_ADD_STORE = (
    "      v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w;\n"
    "      pairSt4<PT>(pair, (size_t)pe[i] * C + hh * (C / 2) + cl0, v);\n"
)
TRANSITION_PREFIX = (
    "        float4 v = pv[i];\n"
    "        if constexpr (RELU) {\n"
    "          float4 b4 = *reinterpret_cast<const float4*>(b2 + c);\n"
    "          a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;\n"
    "        }\n"
)
TRANSITION_ADD_STORE = (
    "        v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w;"
    " pairSt4<PT>(x, row * C + c, v);\n"
)


def round_update(indent: str, value: str) -> str:
    """Emit explicit BF16 RN then exact FP32 widening for a complete float4 update."""
    lines = [f"{indent}if constexpr (std::is_same_v<PT, __nv_bfloat16>) {{\n"]
    for channel in "xyzw":
        field = f"{value}.{channel}"
        lines.append(
            f"{indent}  {field} = __bfloat162float(__float2bfloat16_rn({field}));\n"
        )
    return "".join(lines) + indent + "}\n"


# The triangle must round AFTER projection, optional bias, and the existing
# sigmoid gate product. Its non-BF16 branch keeps the original fused expression.
TRIANGLE_NEW = (
    "      if constexpr (std::is_same_v<PT, __nv_bfloat16>) {\n"
    "        float4 update = make_float4(o.x * sigmH(g01.x), o.y * sigmH(g01.y),\n"
    "                                   o.z * sigmH(g23.x), o.w * sigmH(g23.y));\n"
    + "".join(
        f"        update.{channel} = "
        f"__bfloat162float(__float2bfloat16_rn(update.{channel}));\n"
        for channel in "xyzw"
    )
    + "        v.x += update.x; v.y += update.y; v.z += update.z; v.w += update.w;\n"
    + "      } else {\n"
    + "  " + TRIANGLE_ADD
    + "      }\n"
    + TRIANGLE_STORE
)
PATCHES = {
    "fused256.cuh": (TRIANGLE_ADD + TRIANGLE_STORE, TRIANGLE_NEW),
    "fusedtriangle.cuh": (GRID_ADD_STORE, round_update("      ", "a4") + GRID_ADD_STORE),
    # Only the observed MT==1 epilogue. The MT>1 epilogue reads pairLd4 directly
    # and deliberately does not match TRANSITION_PREFIX.
    "fusedtransition.cuh": (
        TRANSITION_PREFIX + TRANSITION_ADD_STORE,
        TRANSITION_PREFIX + round_update("        ", "a4") + TRANSITION_ADD_STORE,
    ),
}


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


def patch_source_text(name: str, original: str) -> str:
    """Pure source transformation; no CUDA compilation or numerical execution."""
    if hashlib.sha256(original.encode()).hexdigest() != PATCH_INPUT_SHA256[name]:
        raise RuntimeError(f"Pinned patch input changed: {name}")
    old, new = PATCHES[name]
    if original.count(old) != 1:
        raise RuntimeError(f"Residual anchor is not unique in {name}")
    modified = original.replace(old, new, 1)
    if modified.count(new) != 1:
        raise RuntimeError(f"Generated residual replacement is not unique in {name}")
    return modified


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
    precision_path = DIAGNOSTIC / "precision_api.cuh"
    if sha(precision_path) != PRECISION_API_SHA256:
        raise RuntimeError("Pinned C05 diagnostic ABI changed")
    precision = precision_path.read_text()
    for call in STAGE_CALLS:
        if baseline.count(call) != 1 or precision.count(call) != 1:
            raise RuntimeError(f"Diagnostic stage must match the baseline statement: {call}")

    attempt = ROOT / "build_receipts" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    attempt.mkdir(parents=True, exist_ok=False)
    overlay = attempt / "native_source"
    shutil.copytree(native_source, overlay / "af3/src")
    os.symlink(cpp_source, overlay / "cpp", target_is_directory=True)
    for path in (ROOT / "build.py", ROOT / "RESIDUALS.md", precision_path, stage_path):
        shutil.copy2(path, attempt / path.name)
    differences: list[str] = []
    for name in sorted(PATCHES):
        path = overlay / "af3/src" / name
        original = path.read_text()
        modified = patch_source_text(name, original)
        if hashlib.sha256(modified.encode()).hexdigest() != PATCH_OUTPUT_SHA256[name]:
            raise RuntimeError(f"Pinned generated patch output changed: {name}")
        path.write_text(modified)
        differences.extend(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                modified.splitlines(keepends=True),
                fromfile=f"baseline/af3/src/{name}",
                tofile=f"candidate/af3/src/{name}",
            )
        )
    patch_path = attempt / "residual_rounding.patch"
    patch_path.write_text("".join(differences))
    patched_hashes = source_hashes(overlay / "af3/src")
    if tree_digest(patched_hashes) != PATCHED_TREE_SHA256:
        raise RuntimeError("Pinned complete candidate source tree changed")
    changed = {name for name in native_hashes if native_hashes[name] != patched_hashes[name]}
    if changed != set(PATCHES):
        raise RuntimeError("C06 must change exactly its three declared source files")
    source = attempt / "stack_residual.cu"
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
        "intervention": "BF16 materialized update at three observed residual epilogues",
        "candidate_selector": 0,
        "precision_api_sha256": PRECISION_API_SHA256,
        "baseline": {
            "native_revision": NATIVE_REVISION,
            "cpp_revision": CPP_REVISION,
            "stack_stage_sha256": STAGE_SHA256,
            "source_tree_sha256": SOURCE_TREE_SHA256,
            "cpp_headers_sha256": CPP_HEADERS_SHA256,
            "native_source_files": native_hashes,
            "cpp_headers": cpp_hashes,
        },
        "candidate": {
            "source_tree_sha256": PATCHED_TREE_SHA256,
            "native_source_files": patched_hashes,
            "replacement_count_per_file": {name: 1 for name in PATCHES},
        },
        "inputs": {
            os.path.relpath(path, ROOT): sha(path)
            for path in (ROOT / "build.py", ROOT / "RESIDUALS.md", precision_path, stage_path)
        },
        "outputs": {
            str(path.relative_to(attempt)): sha(path)
            for path in (
                source,
                exports,
                patch_path,
                attempt / "compile.log",
                attempt / "precision_api.cuh",
                *(overlay / "af3/src" / name for name in sorted(PATCHES)),
            )
        },
    }
    if code == 0:
        receipt["binary_sha256"] = sha(library)
        receipt["outputs"]["stack_stage.so"] = receipt["binary_sha256"]
        receipt["binary_bytes"] = library.stat().st_size
        shutil.copy2(library, ROOT / "stack_stage.so")
    (attempt / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    shutil.copy2(attempt / "build.json", ROOT / "build.json")
    print(json.dumps({"returncode": code, "seconds": receipt["seconds"], "receipt": str(attempt)}))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
