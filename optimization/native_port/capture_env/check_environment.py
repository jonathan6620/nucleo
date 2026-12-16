"""Verify every frozen installed distribution without initializing CUDA."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tomllib


def main() -> None:
    root = Path(__file__).resolve().parent
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU readiness requires hidden CUDA")
    packages = tomllib.loads((root / "uv.lock").read_text())["package"]
    versions = {}
    for package in packages:
        if "registry" not in package["source"]:
            continue
        actual = importlib.metadata.version(package["name"])
        if actual != package["version"]:
            raise ValueError(f"Wrong installed version: {package['name']}: {actual}")
        versions[package["name"]] = actual
    for name in [
        "torch",
        "triton",
        "numpy",
        "scipy",
        "biotite",
        "rdkit",
        "pandas",
        "sklearn",
        "gemmi",
        "cuequivariance",
        "cuequivariance_torch",
        "cuequivariance_ops_torch",
    ]:
        importlib.import_module(name)
    torch = importlib.import_module("torch")
    if torch.cuda.is_initialized() or torch.cuda.is_available():
        raise RuntimeError("CUDA initialized or visible during CPU readiness")
    print(
        json.dumps(
            {
                "status": "all_frozen_imports_ready",
                "python": sys.version,
                "executable": sys.executable,
                "registry_packages": versions,
                "cuda_initialized": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
