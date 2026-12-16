"""Bounded isolated installation, CCD provenance and CPU-only feature preflight."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def guard() -> dict[str, Any]:
    def query(args: list[str]) -> str:
        return subprocess.run(
            args, check=True, capture_output=True, text=True, timeout=15
        ).stdout.strip()

    gpu = query(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    rows = query(["ps", "-eo", "pid,ppid,comm,args"]).splitlines()[1:]
    names = {
        "nvcc",
        "cicc",
        "ptxas",
        "fatbinary",
        "cc1",
        "cc1plus",
        "gcc",
        "g++",
        "clang",
        "clang++",
        "ninja",
        "make",
        "cmake",
        "ld",
        "ld.lld",
    }
    compilers = [
        row
        for row in rows
        if len(row.split(None, 3)) == 4 and row.split(None, 3)[2] in names
    ]
    result = {
        "utc": utc(),
        "compute_processes": gpu.splitlines(),
        "compiler_processes": compilers,
        "gpu": query(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ]
        ),
    }
    if gpu or compilers:
        raise RuntimeError("Dell is busy: " + json.dumps(result))
    return result


def c03_snapshot(study: Path) -> dict[str, Any]:
    root = study / "cycles/c03"
    files = {
        str(path.relative_to(root)): sha(path)
        for path in [
            root / "pyproject.toml",
            root / "uv.lock",
            root / "environment_receipt.json",
            root / ".venv/pyvenv.cfg",
        ]
    }
    cache = {
        str(path.relative_to(root)): sha(path)
        for path in (root / "layernorm_cache").rglob("*")
        if path.is_file()
    }
    stats = [
        (
            str(path.relative_to(root)),
            path.stat().st_size,
            path.stat().st_mtime_ns,
            path.stat().st_ino,
        )
        for path in sorted((root / ".venv").rglob("*"))
        if path.is_file()
    ]
    return {
        "files": files,
        "layernorm_cache": cache,
        "environment_file_count": len(stats),
        "environment_stat_fingerprint": hashlib.sha256(
            json.dumps(stats).encode()
        ).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    study = root.parent.parent
    source = root / "nucleo_source"
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    deadline = start + 900
    receipt: dict[str, Any] = {
        "status": "started",
        "start_utc": utc(),
        "commands": [],
        "bound_seconds": 900,
        "controller": str(Path(__file__)),
        "pid": os.getpid(),
        "python": sys.version,
        "cpu_only": True,
    }
    plan = json.loads((root / "assets.json").read_text())
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUCLEO_KERNEL_CACHE": str(root / "layernorm_cache"),
        "TORCH_EXTENSIONS_DIR": str(root / "torch_extensions"),
        "PYTHONPATH": str(source),
    }
    env.pop("NUCLEO_DATA_ROOT", None)

    def run(label: str, command: list[str], bound: int, *, require: bool = True) -> int:
        remaining = min(bound, int(deadline - time.perf_counter()))
        if remaining <= 0:
            raise TimeoutError("Setup deadline reached")
        tick = time.perf_counter()
        print(json.dumps({"step": label, "utc": utc()}), flush=True)
        with (
            (args.output / (label + ".stdout.log")).open("w") as out,
            (args.output / (label + ".stderr.log")).open("w") as err,
        ):
            result = subprocess.run(
                command,
                cwd=source if source.exists() else root,
                env=env,
                stdout=out,
                stderr=err,
                timeout=remaining,
            )
        receipt["commands"].append(
            {
                "name": label,
                "argv": command,
                "seconds": time.perf_counter() - tick,
                "returncode": result.returncode,
                "timeout_seconds": remaining,
            }
        )
        if require and result.returncode:
            raise RuntimeError(
                f"{label} failed ({result.returncode}); see retained logs"
            )
        return result.returncode

    lock_path = study / "dell_xps/gpu_cycle.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt["lock_acquired_utc"] = utc()
        print(
            json.dumps(
                {"lock_acquired": str(lock_path), "utc": receipt["lock_acquired_utc"]}
            ),
            flush=True,
        )
        before = c03_snapshot(study)
        receipt["c03_before"] = before
        try:
            receipt["preflight"] = guard()
            receipt["free_disk_before"] = shutil.disk_usage(root).free
            if receipt["free_disk_before"] < 5_000_000_000:
                raise RuntimeError(
                    "Need 5GB free for isolated setup and feature output"
                )
            frozen = json.loads((root / "staging.json").read_text())
            for name, expected in frozen["files"].items():
                if sha(root / name) != expected:
                    raise ValueError("Staging hash differs: " + name)
            for spec in plan["existing_input_files"].values():
                staged = root / "source_inputs" / Path(spec["dell"]).name
                if sha(staged) != spec["sha256"]:
                    raise ValueError("Staged input hash differs")
                target = Path(spec["dell"])
                if target.exists():
                    if sha(target) != spec["sha256"]:
                        raise ValueError("Existing Dell input differs")
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(staged, target)
            if not source.exists():
                shutil.copytree(
                    study / "cycles/c01/nucleo_source",
                    source,
                    ignore=shutil.ignore_patterns(
                        ".git", "release_data", "__pycache__", "*.pyc"
                    ),
                )
                checkpoints = source / "release_data/checkpoints"
                checkpoints.mkdir(parents=True)
                (checkpoints / "nucleo_post_casp.pt").symlink_to(
                    plan["checkpoint"]["dell"]
                )
            uv = study / "dell_xps/.bootstrap/bin/uv"
            sync = [
                str(uv),
                "sync",
                "--frozen",
                "--project",
                str(root),
                "--python",
                "/usr/bin/python3.12",
            ]
            if run("uv_sync_offline", sync + ["--offline"], 180, require=False):
                run("uv_sync_network", sync, 300)
            python = root / ".venv/bin/python"
            run("environment", [str(python), str(root / "check_environment.py")], 90)
            cache = source / "release_data/ccd_cache"
            cache.mkdir(parents=True, exist_ok=True)
            ccd: dict[str, Any] = {
                "schema": "nucleo_ccd_retrieval_v1",
                "provenance": "Newly retrieved public assets; retained parent study supplied URLs but no content hashes",
                "retrieved_utc": utc(),
                "files": {},
            }
            for url in plan["ccd"]["versioned_urls"]:
                name = url.rsplit("/", 1)[1]
                target = cache / name
                if target.exists():
                    raise FileExistsError(
                        "Existing CCD requires prior verified receipt: " + str(target)
                    )
                run(
                    "ccd_head_" + name,
                    [
                        "curl",
                        "--fail",
                        "--location",
                        "--silent",
                        "--show-error",
                        "--head",
                        "--connect-timeout",
                        "20",
                        "--max-time",
                        "45",
                        "--dump-header",
                        str(args.output / (name + ".head.txt")),
                        "--output",
                        "/dev/null",
                        url,
                    ],
                    50,
                )
                run(
                    "ccd_get_" + name,
                    [
                        "curl",
                        "--fail",
                        "--location",
                        "--silent",
                        "--show-error",
                        "--retry",
                        "1",
                        "--retry-max-time",
                        "240",
                        "--connect-timeout",
                        "20",
                        "--max-time",
                        "240",
                        "--max-filesize",
                        "1073741824",
                        "--continue-at",
                        "-",
                        "--dump-header",
                        str(args.output / (name + ".get.txt")),
                        "--output",
                        str(target),
                        url,
                    ],
                    260,
                )
                ccd["files"][name] = {
                    "url": url,
                    "path": str(target),
                    "bytes": target.stat().st_size,
                    "sha256": sha(target),
                    "header_receipt": str(args.output / (name + ".get.txt")),
                }
            (root / "ccd_assets.json").write_text(json.dumps(ccd, indent=2) + "\n")
            receipt["ccd_assets"] = ccd
            command = [
                str(python),
                str(root / "capture_runner.py"),
                "--source",
                str(source),
                "--output",
                str(args.output / "cpu_features"),
                "--mode",
                "cpu-features",
                "--use_wandb",
                "False",
                "--input_json_path",
                str(root / "input_1434.json"),
                "--dump_dir",
                str(args.output / "driver_logs"),
                "--load_checkpoint_dir",
                str(source / "release_data/checkpoints"),
                "--model_name",
                "nucleo_post_casp",
                "--seeds",
                "101",
                "--sample_diffusion.N_sample",
                "1",
                "--data.template.enable_3D",
                "True",
                "--num_workers",
                "0",
                "--postprocess.recipe",
                "none",
            ]
            run("cpu_feature_preflight", command, 300)
            receipt["cpu_feature_receipt"] = {
                "path": str(args.output / "cpu_features/cpu_preflight.json"),
                "sha256": sha(args.output / "cpu_features/cpu_preflight.json"),
            }
            receipt["status"] = "environment_assets_cpu_features_ready"
        except BaseException as exc:
            receipt["status"] = "failed"
            receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            receipt["postflight"] = guard()
            receipt["c03_after"] = c03_snapshot(study)
            receipt["c03_unchanged"] = receipt["c03_after"] == before
            receipt["elapsed_seconds"] = time.perf_counter() - start
            fcntl.flock(lock, fcntl.LOCK_UN)
            receipt["lock_released_utc"] = utc()
            (args.output / "run.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        "status": receipt["status"],
                        "lock_released_utc": receipt["lock_released_utc"],
                        "seconds": receipt["elapsed_seconds"],
                        "c03_unchanged": receipt["c03_unchanged"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
