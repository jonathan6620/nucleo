#!/usr/bin/env python3
"""Stage matching Python headers and compile original Nucleo LayerNorm on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

VERSION = "3.12.3-1ubuntu0.17"
PACKAGE_BYTES = 5683746
PACKAGE_SHA256 = "c123ddab7763e45199e21b4ac8545e705f20a0315b9ada4c236b52fb088c4e16"
SNAPSHOT = "https://snapshot.ubuntu.com/ubuntu/20261101T000000Z"


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=360)
    args = parser.parse_args()
    cycle = args.cycle.resolve()
    root = cycle / "headers"
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    attempt = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    receipt_dir = root / "receipts" / attempt
    receipt_dir.mkdir(parents=True, exist_ok=False)
    (receipt_dir / "toolchain_headers.py").write_text(Path(__file__).read_text())
    started = time.monotonic()
    toolchain_pins = {
        str(path): sha256(path)
        for path in (cycle / "toolchain/env.sh", cycle / "toolchain/toolchain.json")
    }
    receipt: dict[str, Any] = {
        "started_utc": attempt,
        "status": "preparing",
        "receipt_dir": str(receipt_dir),
        "script_sha256": sha256(Path(__file__)),
        "toolchain_v1_pins": toolchain_pins,
        "constraints": {"max_seconds": args.max_seconds, "max_download_bytes": 200_000_000},
        "gpu_execution": False,
        "commands": [],
    }

    def save() -> None:
        content = json.dumps(receipt, indent=2) + "\n"
        (receipt_dir / "headers.json").write_text(content)
        (root / "headers.json").write_text(content)
        (cycle / "headers.json").write_text(content)

    def run(argv: list[str], env: dict[str, str] | None = None) -> str:
        remaining = args.max_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Python header repair deadline reached")
        log = receipt_dir / f"{len(receipt['commands']) + 1:02d}.log"
        entry: dict[str, Any] = {
            "argv": argv, "cwd": str(cycle), "log": str(log), "environment": env or {}
        }
        receipt["commands"].append(entry)
        save()
        print(shlex.join(argv), flush=True)
        with log.open("w") as handle:
            result = subprocess.run(
                argv,
                cwd=cycle,
                env={**os.environ, **(env or {})},
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=remaining,
                check=False,
            )
        entry["returncode"] = result.returncode
        save()
        output = log.read_text()
        if result.returncode:
            raise RuntimeError(f"Command failed ({result.returncode}): {output[-6000:]}")
        return output

    try:
        installed = run(["dpkg-query", "-W", "-f=${Version}", "python3.12"]).strip()
        if installed != VERSION:
            raise RuntimeError(f"Interpreter package mismatch: {installed} != {VERSION}")
        receipt["python"] = {
            "executable": sys.executable,
            "version": sys.version,
            "package_version": installed,
        }
        archive = downloads / f"libpython3.12-dev_{VERSION}_amd64.deb"
        url = f"{SNAPSHOT}/pool/main/p/python3.12/{archive.name}"
        if not archive.exists():
            run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "10",
                    "--max-time",
                    "60",
                    "--max-filesize",
                    str(PACKAGE_BYTES),
                    url,
                    "-o",
                    str(archive),
                ]
            )
        if archive.stat().st_size != PACKAGE_BYTES or sha256(archive) != PACKAGE_SHA256:
            raise RuntimeError("Python development package size/hash mismatch")
        package_version = run(["dpkg-deb", "-f", str(archive), "Version"]).strip()
        if package_version != installed:
            raise RuntimeError("Downloaded package does not match the installed interpreter")
        receipt["package"] = {
            "name": "libpython3.12-dev",
            "version": VERSION,
            "architecture": "amd64",
            "url": url,
            "archive": str(archive),
            "bytes": PACKAGE_BYTES,
            "sha256": PACKAGE_SHA256,
            "use": "headers_only; static library unused",
        }
        prefix = root / "prefix"
        prefix.mkdir(exist_ok=True)
        run(["dpkg-deb", "--extract", str(archive), str(prefix)])
        include = prefix / "usr/include"
        headers = [
            include / "python3.12/Python.h",
            include / "python3.12/pyconfig.h",
            include / "python3.12/patchlevel.h",
            include / "x86_64-linux-gnu/python3.12/pyconfig.h",
        ]
        receipt["header_files"] = [{"path": str(path), "sha256": sha256(path)} for path in headers]
        cpath = f"{include / 'python3.12'}:{include}"
        (root / "env.sh").write_text(
            "# Matching Python headers only; source after toolchain/env.sh.\n"
            f"export CPATH={shlex.quote(cpath)}${{CPATH:+:$CPATH}}\n"
        )
        receipt["environment"] = {"CPATH_prefix": cpath, "env_file": str(root / "env.sh")}
        env = {
            "CPATH": cpath + (":" + os.environ["CPATH"] if os.environ.get("CPATH") else ""),
            "CUDA_VISIBLE_DEVICES": "",
            "TORCH_CUDA_ARCH_LIST": "8.9",
            "MAX_JOBS": "2",
        }
        probe = receipt_dir / "python_headers.cpp"
        probe.write_text(
            "#include <Python.h>\nstatic_assert(PY_MAJOR_VERSION == 3 && PY_MINOR_VERSION == 12);\n"
        )
        run(
            [
                os.environ["CXX"],
                "-std=c++17",
                "-fPIC",
                "-c",
                str(probe),
                "-o",
                str(receipt_dir / "python_headers.o"),
            ],
            env,
        )
        kernel = cycle / "nucleo_source/nucleo/model/layer_norm"
        sources = [kernel / "torch_ext_compile.py", *sorted((kernel / "kernel").glob("*"))]
        source_pins = {str(path): sha256(path) for path in sources if path.is_file()}
        receipt["original_source_pins"] = source_pins
        check = receipt_dir / "compile_original_ln.py"
        cache = root / "kernel_cache"
        check.write_text(
            "import importlib.util, json, pathlib, sys\nimport torch\n"
            f"kernel = pathlib.Path({str(kernel)!r})\n"
            f"cache = pathlib.Path({str(cache)!r})\n"
            "tag = f'{torch.__version__}_{torch.version.cuda}_sm89'.replace('+', '_')\n"
            "build = cache / tag\nbuild.mkdir(parents=True, exist_ok=True)\n"
            "spec = importlib.util.spec_from_file_location(\n"
            "    'original_ln_compile', kernel / 'torch_ext_compile.py')\n"
            "module = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(module)\n"
            "extension = module.compile(name='fast_layer_norm_cuda_v2',\n"
            "    sources=[str(kernel / 'kernel' / name) for name in\n"
            "             ('layer_norm_cuda.cpp', 'layer_norm_cuda_kernel.cu')],\n"
            "    extra_include_paths=[str(kernel / 'kernel')],\n"
            "    build_directory=str(build), capabilities=[(8, 9)])\n"
            "print(json.dumps({'extension': extension.__file__, 'gpu_execution': False}))\n"
        )
        run([sys.executable, str(check)], env)
        if any(sha256(Path(path)) != digest for path, digest in source_pins.items()):
            raise RuntimeError("Pinned original LayerNorm sources changed during verification")
        if any(sha256(Path(path)) != digest for path, digest in toolchain_pins.items()):
            raise RuntimeError("Original compiler environment or manifest changed during repair")
        extensions = sorted(cache.glob("*/fast_layer_norm_cuda_v2.so"))
        if len(extensions) != 1:
            raise RuntimeError("Expected one verified original LayerNorm shared library")
        receipt["extension"] = {
            "path": str(extensions[0]),
            "sha256": sha256(extensions[0]),
            "bytes": extensions[0].stat().st_size,
            "imported": True,
        }
        receipt["reusable_kernel_cache"] = str(cache)
        receipt["metadata"] = [
            {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in sorted(downloads.glob("*.xz"))
        ]
        receipt["total_downloaded_bytes"] = sum(path.stat().st_size for path in downloads.iterdir())
        receipt["status"] = "original_fused_layernorm_compile_import_verified_no_gpu_execution"
    except (OSError, RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
        receipt["status"] = "blocked"
        receipt["error"] = str(exc)
    finally:
        receipt["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
        save()
        print(
            json.dumps(
                {
                    key: receipt.get(key)
                    for key in ("status", "elapsed_seconds", "extension", "environment", "error")
                }
            ),
            flush=True,
        )
    return 0 if receipt["status"].startswith("original_fused_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
