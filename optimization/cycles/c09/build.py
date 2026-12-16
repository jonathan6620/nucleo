#!/usr/bin/env python3
"""Stage the pinned inference-only LayerNorm stream fix; compile only explicitly."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

CYCLE = Path(__file__).resolve().parent
STUDY = CYCLE.parents[1]
MODULE_NAME = "fast_layer_norm_cuda_v2_c09_stream"
ORIGINAL_BINARY_SHA = "425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a"
PATCHED_CUDA_SHA = "edc6859cf039a9fdaa3bb9a1121ddfddf8cbe2df42765ed286f4d597a84e263e"
SOURCE_PINS = {
    "torch_ext_compile.py": "96fb8600cfb5360aa4b79b350e737ac96208806ff1c93654b8cd90da3bf9f31c",
    "kernel/compat.h": "24da65d5e0a58c6483abd60e7a6d6fca7e4abc9303f08c902975c77bdeacbc08",
    "kernel/layer_norm_cuda.cpp": (
        "b03d995042fede126b1e36a8e9c9e73433a598f523ad914789d7aeaeb8ac842d"
    ),
    "kernel/layer_norm_cuda_kernel.cu": (
        "ad75251f6fabbf59bbc83637a9600204c62a20c6ac563a742694bbfc8c0c180a"
    ),
    "kernel/type_shim.h": "824a0dfdb5bfb1316187b3a3f7c10c9b41496b97259ddf84c882152ccec66a7a",
}
ENVIRONMENT_PINS = {
    "cycles/c01/headers.json": "08507f8662a712259e8924dbedabb6b7b5c9cc88148559d1a6e6781a6842263e",
    "cycles/c01/toolchain/env.sh": (
        "22b946e2ff47aaed5f57faa30bdd3dccf336923b78bea79d2af09a42da9b9ca3"
    ),
    "cycles/c01/toolchain/toolchain.json": (
        "86040fc9ff2cf7ae3ccb2e3efdf8e43ec475d228fbf46f635a82bb86cfee40e2"
    ),
    "cycles/c01/headers/env.sh": "832fd23f751aefc3a11e050381117f39e7682254e2ae31de9e208507a1bd33ed",
    "cycles/c03/pyproject.toml": "2c62494f86bc64ffc423c24942e14967738028cf387cd7695d453d02c20ab73f",
    "cycles/c03/uv.lock": "b9a9fd16cfb74a19225b3b61b1dafd043cc33bc07af22a19b5d24831aaa2a550",
    "cycles/c03/environment_receipt.json": (
        "a067df6453158be0d83d27a12debe6160dadd800e71d4181479347f7eaaee680"
    ),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def inventory(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def patch_forward(source: str) -> str:
    """Only the forward host launcher changes; the expected output is pinned."""
    start = source.index("void cuda_layer_norm(")
    end = source.index("\ntemplate <typename T>\nstruct SharedMemory;", start)
    forward = source[start:end]
    require(
        forward.count("<<<grid, block>>>") == 11, "Expected exactly 11 forward launches"
    )
    require(
        forward.count("    // Type dispatch\n") == 1, "Forward dispatch anchor changed"
    )
    patched = forward.replace(
        "    // Type dispatch\n",
        "    const auto stream = at::cuda::getCurrentCUDAStream().stream();\n\n"
        "    // Type dispatch\n",
        1,
    ).replace("<<<grid, block>>>", "<<<grid, block, 0, stream>>>")
    result = source[:start] + patched + source[end:]
    require(
        hashlib.sha256(result.encode()).hexdigest() == PATCHED_CUDA_SHA,
        "Patch hash mismatch",
    )
    return result


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, f"Cannot load {path}")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=STUDY / "cycles/c01/nucleo_source/nucleo/model/layer_norm",
    )
    parser.add_argument("--output", type=Path, default=CYCLE / "build")
    parser.add_argument(
        "--compile", action="store_true", help="CPU compilation; no visible GPUs"
    )
    args = parser.parse_args()
    output = args.output.resolve()
    require(output.is_relative_to(CYCLE), "Build output must stay inside C09")
    require(
        not output.exists(),
        "Preserve earlier builds: choose a fresh C09 output directory",
    )
    originals = {name: args.source / name for name in SOURCE_PINS}
    for name, expected in SOURCE_PINS.items():
        require(
            digest(originals[name]) == expected, f"Original source pin changed: {name}"
        )
    output.mkdir(parents=True)
    staged = output / "source"
    for name, path in originals.items():
        target = staged / name
        target.parent.mkdir(parents=True, exist_ok=True)
        content = path.read_bytes()
        if name == "kernel/layer_norm_cuda_kernel.cu":
            content = patch_forward(content.decode()).encode()
        target.write_bytes(content)
    report: dict[str, Any] = {
        "schema": "nucleo_c09_layernorm_stream_build_v1",
        "status": "prepared",
        "module_name": MODULE_NAME,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_script_sha256": digest(Path(__file__)),
        "original_source_root": str(args.source.resolve()),
        "original_source_pins": SOURCE_PINS,
        "staged_source_pins": inventory(staged),
        "compile_helper_unchanged": True,
        "intervention": "11 forward launch stream arguments plus one current-stream declaration",
        "scope": "inference only; backward unchanged",
        "gpu_execution": False,
    }
    started = time.monotonic()
    try:
        if args.compile:
            require(
                os.environ.get("CUDA_VISIBLE_DEVICES") == "",
                "Build with CUDA_VISIBLE_DEVICES=''",
            )
            for name, expected in ENVIRONMENT_PINS.items():
                require(
                    digest(STUDY / name) == expected, f"Environment pin changed: {name}"
                )
            headers = json.loads((STUDY / "cycles/c01/headers.json").read_text())
            for entry in headers["header_files"]:
                require(
                    digest(Path(entry["path"])) == entry["sha256"],
                    "Python/header pin changed",
                )
            for name, executable in (
                ("CC", "gcc"),
                ("CXX", "g++"),
                ("CUDAHOSTCXX", "g++"),
            ):
                require(
                    os.environ.get(name)
                    == str(STUDY / "cycles/c01/toolchain/bin" / executable),
                    f"Source the pinned toolchain: {name}",
                )
            require(
                os.environ.get("CUDA_HOME") == "/usr/local/cuda-12.9",
                "CUDA compiler changed",
            )
            original_cache = STUDY / "cycles/c03/layernorm_cache"
            before = inventory(original_cache)
            original_binary = (
                original_cache / "2.8.0_cu128_12.8_sm89/fast_layer_norm_cuda_v2.so"
            )
            require(
                digest(original_binary) == ORIGINAL_BINARY_SHA,
                "Original C03 LayerNorm changed",
            )
            import torch

            require(
                torch.__version__ == "2.8.0+cu128", "Use C03's frozen Torch environment"
            )
            require(torch.version.cuda == "12.8", "Torch CUDA runtime changed")
            require(not torch.cuda.is_initialized(), "Build must not initialize CUDA")
            os.environ["MAX_JOBS"] = "1"
            cache = output / "layernorm_cache"
            cache.mkdir()
            compiler = load_module(
                "c09_original_compile_helper", staged / "torch_ext_compile.py"
            )
            extension = compiler.compile(
                name=MODULE_NAME,
                sources=[
                    str(staged / "kernel" / name)
                    for name in ("layer_norm_cuda.cpp", "layer_norm_cuda_kernel.cu")
                ],
                extra_include_paths=[str(staged / "kernel")],
                build_directory=str(cache),
                capabilities=[(8, 9)],
            )
            require(
                not torch.cuda.is_initialized(),
                "Compilation unexpectedly initialized CUDA",
            )
            require(
                before == inventory(original_cache), "Original C03 cache was modified"
            )
            binary = Path(extension.__file__).resolve()
            report.update(
                {
                    "status": "built_cpu_only",
                    "environment_pins": ENVIRONMENT_PINS,
                    "original_cache_unchanged": True,
                    "cache_inventory": inventory(cache),
                    "binary": {
                        "path": str(binary),
                        "sha256": digest(binary),
                        "bytes": binary.stat().st_size,
                    },
                    "environment": {
                        name: os.environ.get(name)
                        for name in (
                            "CC",
                            "CXX",
                            "CUDAHOSTCXX",
                            "CUDA_HOME",
                            "CPATH",
                            "MAX_JOBS",
                        )
                    },
                    "torch": torch.__version__,
                    "torch_cuda": torch.version.cuda,
                }
            )
    except Exception as error:
        report.update(
            {
                "status": "failed",
                "error": {"type": type(error).__name__, "message": str(error)},
            }
        )
        raise
    finally:
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        (output / "build.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps(
                {"status": report["status"], "receipt": str(output / "build.json")}
            )
        )


if __name__ == "__main__":
    main()
