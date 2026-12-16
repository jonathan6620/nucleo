"""Stage/build the isolated Nucleo FP32 uncached denoiser; never run CUDA work.

First runtime: N128/N256, one sample, original conditioning enabled, AMP disabled,
no shared diffusion cache/dropout/diffusion-side atom template injection. C ABI
and contiguous FP32 view structures live in denoiser_bridge.cuh/denoiser_api.cu.
Call create -> bind -> warm -> step -> stats -> destroy. The caller hashes the
actual weights.bin and validates feature/export receipts before create/bind.
The C loader checks exact canonical record names/order/extents and payload size.
Warm performs two full uncached calls and synchronizes outside measurements;
step includes prepareDiffusion + denoiseStep and permits changed x/sigma pointers.
Input FP32 conversion is outside this ABI; compare both arms at the same seam.
No sampler, original cache, graph, full-size or low-precision path is exposed.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
NATIVE_REVISION = "65305ff4581d8ce48e159741ff84da24a31ff04d"
CPP_REVISION = "91cd02173fc13bca227ce3a5d749396fd86a508b"
NATIVE_TREE_SHA = "b0fceca1389ed0f576b0a072e3b2ba43a39a92c44df87a1d27b99d8d2a7a8015"
CPP_TREE_SHA = "615837b378dc282f05203347ca65eff61260a5e89cdfd63b7a48a77fe0a21858"
PLM = {
    "esm2.cuh": "4a2f1c90d284cc0858d8fff5d3a15692a917d5881a52ac2a0459ebd2943a1f58",
    "export.cuh": "13d1ec94d052be874cd26c8d730d260d6d7295dfd4f9548facc080448c51c5ce",
}
DESIGN_SHA = "4a08149f23c48f741be96635f6301e242b3afa59716b65b7e3c97617e2832674"
EXPORTER_SHA = "53b61cd6440f31c5da11f7984eb24e1da8f1c3e52553e4931222a4ea825adad4"
INDEX_SHA = "9f796111be58fbaf815612b70bd232667c9ed3623cdd73b5d4aa8aadb58a6f52"
PAYLOAD_SHA = "19863ff1d6db118e8616486e048efaa2654045cf19ce2ed0da43cfd980688e3b"
PAYLOAD_BYTES = 813_031_748
CANDIDATES = ("denoiser_bridge.cuh", "denoiser_api.cu", "build_denoiser.py")


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_map(directory: Path, *, headers: bool = False) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): sha(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
        and ".git" not in path.relative_to(directory).parts
        and (not headers or path.suffix in {".h", ".hpp", ".cuh", ".inc"})
    }


def tree_sha(files: dict[str, str]) -> str:
    return hashlib.sha256(
        "".join(f"{k}\t{v}\n" for k, v in sorted(files.items())).encode()
    ).hexdigest()


def schema(index: Path) -> str:
    if sha(index) != INDEX_SHA:
        raise ValueError("Actual canonical weight index SHA256 changed")
    data = json.loads(index.read_text())
    if (
        data["schema"] != "nucleo_diffusion_identity_weights_v1"
        or data["storage"]["sha256"] != PAYLOAD_SHA
        or data["storage"]["bytes"] != PAYLOAD_BYTES
        or data["normalization_folding"]
        or data["quantization"]
        or data["omitted_source_keys"]
        or data["derived_records"]
        or len(data["records"]) != 737
        or len(data["source_tensors"]) != 769
        or not all(row["inverse_layout_equal"] for row in data["source_tensors"])
    ):
        raise ValueError("Canonical weight export proof/schema changed")
    lines = [
        "// Generated from the pinned canonical index; no tensor arithmetic or output rewrite.",
        "struct NucleoExpected { const char* name; uint64_t offset, length; };",
        f'inline constexpr const char* kCanonicalSHA256 = "{PAYLOAD_SHA}";',
        f"inline constexpr uint64_t kCanonicalBytes = {PAYLOAD_BYTES}ull;",
        "inline constexpr NucleoExpected kExpected[] = {",
    ]
    offset = 0
    names: set[str] = set()
    for row in data["records"]:
        name, length = row["name"], row["length_bytes"]
        if (
            not re.fullmatch(r"[A-Za-z0-9_.]+", name)
            or name in names
            or row["dtype"] != "<f4"
            or row["offset_bytes"] != offset
            or length != math.prod(row["shape"]) * 4
            or length <= 0
        ):
            raise ValueError("Canonical record layout is inconsistent")
        names.add(name)
        lines.append(f'  {{"{name}", {offset}ull, {length}ull}},')
        offset += length
    if offset != PAYLOAD_BYTES:
        raise ValueError("Canonical extent mismatch")
    return "\n".join([*lines, "};", "inline constexpr size_t kExpectedCount = 737;", ""])


def patched_sources(native: Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Only exact, count-checked replacements; the build retains before/after/diff."""
    result = {
        name: (native / name).read_text() for name in ("common.cuh", "atom.cuh", "diffusion.cuh")
    }
    changes: list[dict[str, str]] = []

    def replace(file: str, label: str, before: str, after: str, count: int = 1) -> None:
        if result[file].count(before) != count:
            raise ValueError(f"Source anchor changed: {file}:{label}")
        result[file] = result[file].replace(before, after)
        changes.append(
            {
                "file": file,
                "label": label,
                "matched_occurrences": str(count),
                "before_sha256": hashlib.sha256(before.encode()).hexdigest(),
                "after_sha256": hashlib.sha256(after.encode()).hexdigest(),
            }
        )

    replace(
        "common.cuh",
        "freeze-direct-allocations",
        "template <class T> T* dallocT(size_t n) {\n",
        "template <class T> T* dallocT(size_t n) {\n"
        "  if (NUCLEO_DENOISER_FROZEN) throw std::runtime_error("
        '"Denoiser direct allocation after warmup");\n',
    )
    replace(
        "common.cuh",
        "freeze-derived-allocations",
        "template <class T> T* poolAllocT(size_t n) {\n",
        "template <class T> T* poolAllocT(size_t n) {\n"
        "  if (NUCLEO_DENOISER_FROZEN) throw std::runtime_error("
        '"Denoiser held allocation after warmup");\n',
    )
    replace(
        "common.cuh",
        "freeze-scratch-growth",
        "  auto& [p, have] = SCRATCH[name];\n  if (have < n * sizeof(T)) {\n",
        "  auto& [p, have] = SCRATCH[name];\n  if (have < n * sizeof(T)) {\n"
        "    if (NUCLEO_DENOISER_FROZEN) throw std::runtime_error("
        '"Denoiser scratch growth after warmup: " + name);\n',
    )
    replace(
        "atom.cuh",
        "bridge-include",
        '#include "../../plm/export.cuh"\n',
        '#include "../../plm/export.cuh"\n#include "denoiser_bridge.cuh"\n',
    )
    replace(
        "atom.cuh",
        "original-full-reference-features",
        "  float* cond = perAtomConditioning(refPrefix, (int)atoms);\n",
        "  float* cond = nucleo_bridge::referenceEmbedding(refPrefix, (int)atoms);\n",
    )
    replace(
        "atom.cuh",
        "physical-query-presence",
        '  convert(t2q, Fdev("batch.refMask"), o.qMask, 1);\n',
        '  convert(t2q, Fdev("nucleo.physicalPresence"), o.qMask, 1);\n',
    )
    replace(
        "atom.cuh",
        "physical-aggregation-counts",
        '      Fdev("batch.refMask"), o.tokenAct, rows, sh.tokens, '
        "sh.dense, o.perToken, q1, snProj);",
        '      Fdev("nucleo.physicalPresence"), o.tokenAct, rows, sh.tokens, '
        "sh.dense, o.perToken, q1, snProj);",
        2,
    )
    replace(
        "atom.cuh",
        "original-local-padding-bias",
        "      float maskBias = keyMasked ? -1e9f * ((1.f - qMask[qm]) + (1.f - kMask[krow]))\n"
        "                                 : 1e9f * (qMask[qm] - 1.f) * (kMask[krow] - 1.f);\n",
        "      float maskBias = nucleo_bridge::paddingBias(qMask[qm], kMask[krow]);\n",
    )
    start = (
        '  float* qPos = scratch<float>("enc.qPos", qRows * 3); '
        'float* kPos = scratch<float>("enc.kPos", kRows * 3);\n'
    )
    end = (
        '  float* h1 = scratch<float>("enc.h1", pairRows * Cp); '
        'float* h2 = scratch<float>("enc.h2", pairRows * Cp);\n'
    )
    text = result["atom.cuh"]
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError("Original atom-pair construction anchors changed")
    old = text[text.index(start) : text.index(end)]
    replace(
        "atom.cuh",
        "original-local-pair-fields-and-add-order",
        old,
        "  size_t pairRows = qRows * sh.keys;\n"
        "  o.qUid = o.kUid = nullptr;  // Chai/same-reference attention is not admitted.\n"
        "  o.pair = nucleo_bridge::originalAtomPair(E, row, col, tp, pairRows, sh.tokens);\n",
    )
    replace(
        "atom.cuh",
        "reject-unsupported-chai-mask",
        "  if (chai) {\n"
        "    size_t per = (size_t)sh.subsets * o.heads * sh.queries * sh.keys;\n"
        "    for (float* pl : logits)\n"
        "      sameRefSpaceMaskK<<<blocks(per), 256, 0, STREAM>>>("
        "pl, qUid, tq.mask, kUid, tk.mask, sh.subsets, o.heads, sh.queries,\n"
        "                                                         sh.keys);\n"
        "  }\n",
        '  if (chai) throw std::runtime_error("Nucleo bridge does not admit Chai atom masking");\n',
    )
    replace(
        "diffusion.cuh",
        "original-relp-rows",
        "        pairFeaturesK<<<blocks(r * (trunkWidth + rel)), 256, 0, STREAM>>>("
        'trunkPair, Idev("batch.features.residueIndex"),\n'
        '          Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"), '
        'Idev("batch.features.entityId"),\n'
        '          Idev("batch.features.symId"), outRows, n, trunkWidth, 32, 2, p0, r);\n',
        "        nucleo_bridge::relativeRows(outRows, trunkWidth, p0, r);\n",
    )
    replace(
        "diffusion.cuh",
        "device-constant-preparation-noise",
        "  setNoise(SIGMA_DATA);\n",
        "  nucleo_bridge::setPreparationNoise(noiseParams);\n",
    )
    return result, changes


def verify(native: Path, cpp: Path, plm: Path, port: Path, index: Path) -> dict[str, Any]:
    for path, expected in [
        (port / "DENOISER_ABI.md", DESIGN_SHA),
        (port / "export_diffusion.py", EXPORTER_SHA),
    ]:
        if sha(path) != expected:
            raise ValueError(f"Pinned design/exporter changed: {path}")
    native_files, cpp_files = file_map(native), file_map(cpp, headers=True)
    if len(native_files) != 30 or tree_sha(native_files) != NATIVE_TREE_SHA:
        raise ValueError("Pinned native 30-file tree changed")
    if len(cpp_files) != 87 or tree_sha(cpp_files) != CPP_TREE_SHA:
        raise ValueError("Pinned cpp 87-header tree changed")
    for name, expected in PLM.items():
        if sha(plm / name) != expected:
            raise ValueError(f"Pinned plm include changed: {name}")
    text = schema(index)
    patched, changes = patched_sources(native)
    return {
        "native_revision": NATIVE_REVISION,
        "cpp_revision": CPP_REVISION,
        "native_files": native_files,
        "cpp_headers": cpp_files,
        "plm_headers": PLM,
        "design_sha256": DESIGN_SHA,
        "canonical_index_sha256": INDEX_SHA,
        "canonical_payload_sha256": PAYLOAD_SHA,
        "canonical_payload_bytes": PAYLOAD_BYTES,
        "canonical_records": 737,
        "canonical_sources": 769,
        "schema_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "patched_source_sha256": {
            name: hashlib.sha256(value.encode()).hexdigest() for name, value in patched.items()
        },
        "patches": changes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=Path, default=ROOT, help="Pinned design/exporter directory")
    parser.add_argument("--native-source", type=Path)
    parser.add_argument("--cpp-source", type=Path)
    parser.add_argument("--plm-source", type=Path)
    parser.add_argument("--weights-index", type=Path)
    parser.add_argument(
        "--output", type=Path, help="New receipt/staging directory; refuses an existing path"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify-only", action="store_true")
    group.add_argument(
        "--stage-only",
        action="store_true",
        help="Write staged source/receipt; do not invoke a compiler",
    )
    args = parser.parse_args()
    study = args.port.parent
    native = args.native_source or study / "cycles/c01/native_source/af3/src"
    cpp = args.cpp_source or study / "cycles/c01/native_source/cpp"
    plm = args.plm_source or native.parent.parent / "plm"
    index = (
        args.weights_index
        or args.port / "exports/diffusion_identity_20261216T181434Z/identity/weights.json"
    )
    baseline = verify(native, cpp, plm, args.port, index)
    candidates = {name: sha(ROOT / name) for name in CANDIDATES}
    if args.verify_only:
        print(
            json.dumps({"verified": True, "baseline": baseline, "candidate": candidates}, indent=2)
        )
        return
    if not args.stage_only and (not os.environ.get("CUDA_HOME") or not os.environ.get("CXX")):
        raise ValueError("CUDA_HOME and CXX must name the pinned CUDA/GCC toolchain")
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{time.time_ns() % 10**9:09d}"
    output = (args.output or ROOT / "denoiser_builds" / stamp).resolve()
    output.mkdir(parents=True, exist_ok=False)
    overlay = output / "native_source"
    shutil.copytree(native, overlay / "af3/src")
    for relative in baseline["cpp_headers"]:
        destination = overlay / "cpp" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cpp / relative, destination)
    (overlay / "plm").mkdir()
    for name in PLM:
        shutil.copy2(plm / name, overlay / "plm" / name)
    if file_map(overlay / "af3/src") != baseline["native_files"]:
        raise ValueError("Staged original native tree differs from the pinned source")
    if file_map(overlay / "cpp", headers=True) != baseline["cpp_headers"]:
        raise ValueError("Staged cpp headers differ from the pinned source")
    if {name: sha(overlay / "plm" / name) for name in PLM} != PLM:
        raise ValueError("Staged plm headers differ from the pinned source")
    for name in CANDIDATES:
        shutil.copy2(ROOT / name, output / name)
    shutil.copy2(args.port / "DENOISER_ABI.md", output / "DENOISER_ABI.md")
    shutil.copy2(index, output / "canonical_weights.json")
    shutil.copy2(ROOT / "denoiser_bridge.cuh", overlay / "af3/src/denoiser_bridge.cuh")
    patched, changes = patched_sources(native)
    patch_text = ""
    for name, after in patched.items():
        before = (native / name).read_text()
        (output / (name + ".original")).write_text(before)
        (overlay / "af3/src" / name).write_text(after)
        patch_text += "".join(
            difflib.unified_diff(
                before.splitlines(True),
                after.splitlines(True),
                fromfile="original/" + name,
                tofile="staged/" + name,
            )
        )
    (output / "native.patch").write_text(patch_text)
    (output / "denoiser_schema.inc").write_text(schema(index))
    (output / "exports.map").write_text("{ global: nucleo_denoiser_*; local: *; };\n")
    command: list[str] = []
    status = "staged"
    code: int | None = None
    elapsed = 0.0
    failure: str | None = None
    if not args.stage_only:
        cuda = Path(os.environ["CUDA_HOME"])
        command = [
            str(cuda / "bin/nvcc"),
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
            str(output / "denoiser_api.cu"),
            str(overlay / "af3/src/fp8pair.cu"),
            "-Xlinker=--no-undefined",
            "-Xlinker=--version-script=" + str(output / "exports.map"),
            "-lcublas",
            "-lcublasLt",
            "-ldl",
            "-o",
            str(output / "denoiser.so"),
        ]
        before_time = time.monotonic()
        with (output / "compile.log").open("w") as log:
            try:
                result = subprocess.run(
                    command,
                    cwd=output,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=600,
                    check=False,
                )
                code = result.returncode
            except subprocess.TimeoutExpired:
                code, failure = 124, "Compilation exceeded 600 seconds"
            except OSError as exc:
                code, failure = 127, f"{type(exc).__name__}: {exc}"
        elapsed = time.monotonic() - before_time
        status = "compiled" if code == 0 else "failed"
    receipt = {
        "schema": "nucleo_fp32_uncached_denoiser_build_v1",
        "status": status,
        "compiled": status == "compiled",
        "gpu_work": False,
        "baseline": baseline,
        "candidate": candidates,
        "patches": changes,
        "staged_files": file_map(output),
        "command": command,
        "cwd": str(output),
        "environment_overrides": {"CUDA_VISIBLE_DEVICES": ""},
        "exit_code": code,
        "seconds": elapsed,
        "failure": failure,
        "library_sha256": sha(output / "denoiser.so") if status == "compiled" else None,
    }
    (output / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {"status": status, "output": str(output), "build_sha256": sha(output / "build.json")}
        )
    )
    if code is not None and code != 0:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
