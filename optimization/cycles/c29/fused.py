"""Build the fused input gate and run the frozen C17 and C16 controls."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
CYCLES = ROOT.parent
C25 = CYCLES / "c25"
PARENT = C25 / "build_receipts/attempt01"
PIN = "c473ae1b825bdbd6306ab3dd40fa82074f98d63cbd7ccba9f4112f19c36ded6a"
HEADER = "bf16_triangle.cuh"
TAPS = "tap_functions.inc"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_loop(source: str) -> str:
    start = source.index(
        "  for (size_t first = 0; first < rows; first += state.chunk_rows)"
    )
    end = source.index("\n  }\n", start) + 5
    old = source[start:end]
    require(
        old.count("project(") == 2 and "gatedInput<<<" in old, "Unexpected input loop"
    )
    return old


def patch(header: str, taps: str) -> tuple[str, str]:
    old = input_loop(header)
    require(input_loop(taps) == old, "Instrumented input path changed")
    launch = "  fused::launchInput(x, w, mask, a, b, rows, incoming);\n"
    start = header.index("// One 256-thread block")
    end = header.index("__global__ void gatedResidual(", start)
    code = (ROOT / "fused.cuh").read_text()
    return (
        (header[:start] + code + "\n" + header[end:]).replace(old, launch, 1),
        taps.replace(old, launch, 1),
    )


def inputs() -> dict[str, str]:
    require(sha(PARENT / "build.json") == PIN, "C25 build receipt changed")
    parent = json.loads((PARENT / "build.json").read_text())
    require(sha(C25 / "tiled.py") == parent["builder"], "C25 builder changed")
    sys.path.insert(0, str(C25))
    baseline = importlib.import_module("tiled")
    files: dict[str, str] = baseline.sources()
    files[HEADER] = parent["header"]
    for name, digest in files.items():
        require(sha(PARENT / name) == digest, f"C25 input changed: {name}")
    return files


def prepare(out: Path, write: bool) -> dict[str, Any]:
    files = inputs()
    header, taps = patch((PARENT / HEADER).read_text(), (PARENT / TAPS).read_text())
    changes = {HEADER: header.encode(), TAPS: taps.encode()}
    for name in files:
        data = changes[name] if name in changes else (PARENT / name).read_bytes()
        dest = out / name
        if write:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                stream.write(data)
        require(dest.read_bytes() == data, f"Build source changed: {name}")
    command = json.loads((PARENT / "build.json").read_text())["command"]
    argv = [s.replace(str(PARENT), str(out)) for s in command]
    require(argv[-1] == str(out / "stack_stage.so"), "Unexpected compile destination")
    return dict(
        parent=PIN,
        builder=sha(Path(__file__)),
        kernel=sha(ROOT / "fused.cuh"),
        header=sha(out / HEADER),
        taps=sha(out / TAPS),
        command=argv,
    )


def build(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=False)
    record = prepare(out, True)
    with (out / "compile.log").open("x") as log:
        code = subprocess.run(
            record["command"],
            cwd=out,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=os.environ | {"CUDA_VISIBLE_DEVICES": ""},
            timeout=600,
        ).returncode
    record.update(
        exit_code=code, binary=sha(out / "stack_stage.so") if code == 0 else None
    )
    (out / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    return code


def verify(args: argparse.Namespace, report: dict[str, Any]) -> str:
    out = args.build_receipt.parent
    require(sha(args.build_receipt) == args.build_sha256, "Receipt pin mismatch")
    require(args.library == out / "stack_stage.so", "Unexpected library")
    binary = sha(args.library)
    expected = prepare(out, False)
    expected.update(exit_code=0, binary=binary)
    require(
        json.loads(args.build_receipt.read_text()) == expected, "Build proof failed"
    )
    report["build"] = expected
    report["candidate"] = ROOT.name
    return binary


def main() -> int:
    if sys.argv[1:2] == ["build"]:
        return build(Path(sys.argv[2]).resolve())
    observe = sys.argv[1:2] == ["observe"]
    if observe:
        sys.argv.pop(1)
    sys.path[:0] = [str(CYCLES / "c17"), str(CYCLES / "c16")]
    harness: Any = importlib.import_module(
        "compare_intermediates" if observe else "compare_triangle"
    )
    harness.verify_build = verify
    return int(harness.main())


if __name__ == "__main__":
    raise SystemExit(main())
