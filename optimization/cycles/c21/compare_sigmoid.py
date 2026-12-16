#!/usr/bin/env python3
"""C21 sigmoid-only repair over C18 under the unchanged C17 N128 observations."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parents[1]
C17 = ROOT.parent / "c17"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_build(args: argparse.Namespace, report: dict[str, Any]) -> str:
    require(digest(args.build_receipt) == args.build_sha256, "C21 receipt SHA mismatch")
    record = json.loads(args.build_receipt.read_text())
    require(
        record["schema"] == "nucleo_c21_triangle_sigmoid_build_v1"
        and record["status"] == "compiled"
        and record["exit_code"] == 0,
        "C21 was not compiled successfully",
    )
    builder = load_module("_c21_build_verifier", ROOT / "build.py")
    parent = builder.parent_builder()
    evidence = builder.verify_evidence()
    require(record["c16"] == builder.C16_PINS, "C16 source pins changed")
    require(record["c17"] == builder.C17_PINS, "C17 source pins changed")
    require(record["c18"] == builder.C18_PINS, "C18 source pins changed")
    require(record["evidence"] == evidence, "Recovered compilation evidence changed")
    for name in ("build.py", "sigmoid.cuh"):
        require(
            record["candidate"][name] == record["inputs"][name] == digest(ROOT / name),
            "C21 candidate differs from its build",
        )
    original = (builder.C16 / "bf16_triangle.cuh").read_text()
    patched, norm_proof, sigmoid_proof = builder.repair_header(
        original, (ROOT / "sigmoid.cuh").read_text()
    )
    generated, tap_proof = builder.generate_taps(patched)
    require(
        (generated, tap_proof) == builder.generate_taps(original)
        and record["tap_proof"] == tap_proof
        and record["norm_proof"] == norm_proof
        and record["sigmoid_proof"] == sigmoid_proof
        and record["inputs"]["bf16_triangle.cuh"] == sigmoid_proof["patched_header_sha256"]
        and record["inputs"]["tap_functions.inc"] == hashlib.sha256(generated.encode()).hexdigest(),
        "C21 sigmoid-only reverse proof or unchanged C17 observations failed",
    )
    expected_copies = {
        "c16_original_bf16_triangle.cuh": builder.C16_PINS["bf16_triangle.cuh"],
        "triangle_api.cuh": builder.C16_PINS["triangle_api.cuh"],
        "c16_build.py": builder.C16_PINS["build.py"],
        "c17_build.py": builder.C17_PINS["build.py"],
        "triangle_taps.cuh": builder.C17_PINS["triangle_taps.cuh"],
        "c18_build.py": builder.C18_PINS["build.py"],
        "norm128.cuh": builder.C18_PINS["norm128.cuh"],
        "review_artifacts.json": builder.EVIDENCE_SHA,
    }
    require(
        all(record["inputs"][name] == expected for name, expected in expected_copies.items()),
        "A preserved baseline or observation artifact changed",
    )
    baseline = record["baseline"]
    require(
        parent.tree_digest(baseline["native_source_files"]) == parent.SOURCE_TREE_SHA256
        and parent.tree_digest(baseline["cpp_headers"]) == parent.CPP_HEADERS_SHA256,
        "Pinned native header trees changed",
    )
    stage = (STUDY / "cycles/c01/stack_stage.cu").read_bytes()
    precision = (STUDY / "cycles/c05/precision_api.cuh").read_bytes()
    require(
        hashlib.sha256(stage).hexdigest() == parent.STAGE_SHA256
        and hashlib.sha256(precision).hexdigest() == parent.PRECISION_SHA256,
        "Original C01/C05 prefix changed",
    )
    prefix = stage + b"\n" + precision + b'\n#include "triangle_api.cuh"\n'
    require(
        record["preserved_c16_prefix_bytes"] == len(prefix)
        and record["preserved_c16_prefix_sha256"] == hashlib.sha256(prefix).hexdigest()
        and record["inputs"]["stack_triangle_taps.cu"]
        == hashlib.sha256(prefix + b'#include "triangle_taps.cuh"\n').hexdigest(),
        "The original translation-unit prefix changed",
    )
    require(
        all(
            flag in record["command"]
            for flag in ("-O1", "-std=c++17", "-gencode=arch=compute_89,code=sm_89")
        )
        and "--use_fast_math" not in record["command"],
        "Compiler settings changed",
    )
    binary = digest(args.library)
    require(
        record["binary_sha256"] == binary and record["binary_bytes"] == args.library.stat().st_size,
        "C21 library differs from its pinned build",
    )
    report["build"] = {
        "receipt": str(args.build_receipt),
        "sha256": args.build_sha256,
        "binary_sha256": binary,
        "norm_proof": norm_proof,
        "sigmoid_proof": sigmoid_proof,
        "tap_proof": tap_proof,
        "c16": record["c16"],
        "c17": record["c17"],
        "c18": record["c18"],
        "candidate": record["candidate"],
        "compilation_manifest_sha256": builder.EVIDENCE_SHA,
        "parent_diagnostic_sha256": builder.RESULT_SHA,
    }
    return binary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "build-receipt", "states", "weights", "capture", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--build-sha256", required=True)
    parser.add_argument("--tokens", type=int, choices=(128,), default=128)
    args = parser.parse_args()
    for name in ("library", "build_receipt", "states", "weights", "capture", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "schema": "nucleo_c21_triangle_sigmoid_diagnostic_v1",
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "script_sha256": digest(Path(__file__)),
        "observer_sha256": digest(C17 / "observers.py"),
        "tokens": 128,
        "loaded_native_depth": 48,
        "original_blocks": [0, 47],
        "candidate_flags": 0,
        "limits": {"relative_rms": 1e-4, "scaled_max": 1e-3},
        "intervention": "Only sigmoid scalar lowering over frozen C18 normalization",
        "raw_bitwise_required_for_observation_controls": True,
        "candidate_full48_composition": False,
        "correctness": [],
        "resource_checks": [],
        "timings": [],
        "trace": {
            "executed": False,
            "reason": "C17 observation diagnostic reused unchanged; no resident speed claim",
        },
    }
    code = 1
    try:
        builder = load_module("_c21_protocol_builder", ROOT / "build.py")
        builder.parent_builder()
        builder.verify_evidence()
        sys.path.insert(0, str(C17))
        parent = load_module("_c21_c17_protocol", C17 / "compare_intermediates.py")
        require(report["limits"] == parent.LIMITS, "Frozen C17 numerical limits changed")
        require(report["original_blocks"] == list(parent.BLOCKS), "Frozen C17 cases changed")
        report["reused_protocol"] = {
            "path": str(C17 / "compare_intermediates.py"),
            "sha256": builder.C17_PINS["compare_intermediates.py"],
        }
        # Replace only the private harness's receipt validator. Its run function,
        # model methods, observers, controls and numerical limits stay untouched.
        parent.verify_build = verify_build
        reuse, modules = parent.c16.load_modules(report)
        parent.run(args, report, reuse, modules)
        code = 0 if report["status"] == "completed" and report["diagnostic_controls_passed"] else 2
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()
    finally:
        report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        (args.output / "result.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
