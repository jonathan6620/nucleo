"""Build or verify a single replacement of C21 gatedInput in an isolated copy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "c21/build_receipts/attempt01"
RECEIPT = "4c17a66712ea7b19e093d4097e44ff6a10d8a755225a2a6e607b5c0ff6e5c3e7"


def sha(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def sources() -> dict[str, str]:
    assert sha(PARENT / "build.json") == RECEIPT
    parent = json.loads((PARENT / "build.json").read_text())
    files = dict(parent["inputs"])
    for name in ("stack_stage.so", "compile.log"):
        del files[name]
    for label, prefix in (("native_source_files", "af3/src"), ("cpp_headers", "cpp")):
        for name, digest in parent["baseline"][label].items():
            files[f"native_source/{prefix}/{name}"] = digest
    return files


def patched() -> bytes:
    header = (PARENT / "bf16_triangle.cuh").read_bytes()
    start = header.index(b"__global__ void gatedInput(")
    stop = header.index(b"__global__ void gatedResidual(", start)
    kernel = (ROOT / "gated_input.cuh").read_bytes()
    assert (
        kernel.startswith(b"// One 256-thread block")
        and kernel.count(b"__global__") == 1
    )
    return header[:start] + kernel + b"\n" + header[stop:]


def command(out: Path) -> list[str]:
    parent = json.loads((PARENT / "build.json").read_text())
    return [token.replace(parent["cwd"], str(out)) for token in parent["command"]]


def build(out: Path) -> None:
    files = sources()
    out.mkdir(parents=True, exist_ok=False)
    for name, digest in files.items():
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PARENT / name, dest)
        assert sha(dest) == digest, name
    header = out / "bf16_triangle.cuh"
    header.write_bytes(patched())
    argv = command(out)
    with (out / "compile.log").open("x") as log:
        code = subprocess.run(
            argv,
            cwd=out,
            env=os.environ | {"CUDA_VISIBLE_DEVICES": ""},
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=600,
        ).returncode
    receipt = dict(
        schema="nucleo_c25_tiled_input_v1",
        parent=RECEIPT,
        command=argv,
        exit_code=code,
        kernel=sha(ROOT / "gated_input.cuh"),
        builder=sha(Path(__file__)),
        header=sha(header),
        binary=sha(out / "stack_stage.so") if code == 0 else None,
    )
    (out / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    raise SystemExit(code)


def verify_build(args: argparse.Namespace, report: dict[str, Any]) -> str:
    assert sha(args.build_receipt) == args.build_sha256
    receipt = json.loads(args.build_receipt.read_text())
    out = args.build_receipt.parent
    assert (
        receipt["schema"] == "nucleo_c25_tiled_input_v1" and receipt["exit_code"] == 0
    )
    assert receipt["parent"] == RECEIPT and receipt["command"] == command(out)
    assert (
        sha(ROOT / "gated_input.cuh") == receipt["kernel"]
        and sha(Path(__file__)) == receipt["builder"]
    )
    for name, digest in sources().items():
        if name == "bf16_triangle.cuh":
            assert (
                sha(PARENT / name) == digest and (out / name).read_bytes() == patched()
            )
            assert sha(out / name) == receipt["header"]
        else:
            assert sha(out / name) == digest, name
    binary = sha(args.library)
    assert args.library == out / "stack_stage.so" and binary == receipt["binary"]
    report["build"] = receipt
    report["schema"] = "nucleo_c25_tiled_input_shapes_v1"
    return binary


if __name__ == "__main__":
    import importlib
    import sys

    if sys.argv[1:2] == ["build"]:
        build(Path(sys.argv[2]).resolve())
    sys.path.insert(0, str(ROOT.parent / "c16"))
    harness: Any = importlib.import_module("compare_triangle")
    harness.verify_build = verify_build
    raise SystemExit(harness.main())
