"""A separate locked repair: resume CCD data, then actual CPU feature preflight."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

from run_setup import c03_snapshot, guard, sha, utc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-attempt", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    study = root.parent.parent
    source = root / "nucleo_source"
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    receipt: dict[str, Any] = {
        "status": "started",
        "start_utc": utc(),
        "commands": [],
        "bound_seconds": 900,
        "controller_sha256": sha(Path(__file__)),
        "prior_attempt": str(args.prior_attempt),
    }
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

    def run(label: str, command: list[str], bound: int) -> None:
        remaining = min(bound, int(start + 900 - time.perf_counter()))
        if remaining <= 0:
            raise TimeoutError("Repair deadline reached")
        tick = time.perf_counter()
        record: dict[str, Any] = {
            "name": label,
            "argv": command,
            "timeout_seconds": remaining,
        }
        receipt["commands"].append(record)
        print(json.dumps({"step": label, "utc": utc()}), flush=True)
        try:
            with (
                (args.output / (label + ".stdout.log")).open("w") as out,
                (args.output / (label + ".stderr.log")).open("w") as err,
            ):
                result = subprocess.run(
                    command,
                    cwd=source,
                    env=env,
                    stdout=out,
                    stderr=err,
                    timeout=remaining,
                )
            record["returncode"] = result.returncode
            if result.returncode:
                raise RuntimeError(f"{label} failed; see retained logs")
        finally:
            record["seconds"] = time.perf_counter() - tick

    with (study / "dell_xps/gpu_cycle.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt["lock_acquired_utc"] = utc()
        print(
            json.dumps({"lock_acquired_utc": receipt["lock_acquired_utc"]}), flush=True
        )
        before = c03_snapshot(study)
        receipt["c03_before"] = before
        try:
            receipt["preflight"] = guard()
            for name, expected in json.loads(
                (root / "resume_staging.json").read_text()
            )["files"].items():
                if sha(root / name) != expected:
                    raise ValueError("Repair source changed: " + name)
            python = root / ".venv/bin/python"
            run("environment", [str(python), str(root / "check_environment.py")], 90)
            run(
                "ccd_ranges",
                [
                    str(python),
                    str(root / "resume_ccd.py"),
                    "--cache",
                    str(source / "release_data/ccd_cache"),
                    "--work",
                    str(args.output / "ccd_ranges"),
                    "--prior-attempt",
                    str(args.prior_attempt),
                ],
                540,
            )
            final = root / "ccd_assets.json"
            if final.exists():
                raise FileExistsError("Do not overwrite CCD provenance")
            shutil.copy2(args.output / "ccd_ranges/ccd_assets.json", final)
            command = json.loads((root / "capture_plan.json").read_text())["command"]
            for option, value in {
                "--mode": "cpu-features",
                "--output": str(args.output / "cpu_features"),
                "--dump_dir": str(args.output / "driver_logs"),
            }.items():
                command[command.index(option) + 1] = value
            if command[command.index("--mode") + 1] != "cpu-features":
                raise RuntimeError("CPU-only repair mode required")
            run("cpu_feature_preflight", command, 300)
            receipt["ccd_assets_sha256"] = sha(final)
            receipt["cpu_preflight_sha256"] = sha(
                args.output / "cpu_features/cpu_preflight.json"
            )
            receipt["status"] = "assets_and_actual_cpu_features_ready"
        except BaseException as exc:
            receipt["status"] = "failed"
            receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            try:
                receipt["postflight"] = guard()
                receipt["c03_after"] = c03_snapshot(study)
                receipt["c03_unchanged"] = receipt["c03_after"] == before
            except Exception as exc:
                receipt["postflight_error"] = str(exc)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
                receipt["lock_released_utc"] = utc()
                receipt["elapsed_seconds"] = time.perf_counter() - start
                (args.output / "run.json").write_text(
                    json.dumps(receipt, indent=2) + "\n"
                )
                print(
                    json.dumps(
                        {
                            "status": receipt["status"],
                            "lock_released_utc": receipt["lock_released_utc"],
                            "seconds": receipt["elapsed_seconds"],
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
