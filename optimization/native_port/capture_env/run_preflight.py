"""Versioned missing-helper repair, CPU regressions, and actual feature preflight."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

from run_setup import c03_snapshot, guard, sha, utc


def memory() -> dict[str, int]:
    return {
        key: int(value.strip().split()[0]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        for key, value in [line.split(":", 1)]
        if key in {"MemTotal", "MemAvailable", "SwapFree"}
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    study = root.parent.parent
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    receipt: dict[str, Any] = {
        "status": "started",
        "start_utc": utc(),
        "commands": [],
        "bound_seconds": 420,
        "controller_sha256": sha(Path(__file__)),
        "repair": "Stage revised frozen helper with bounded logical hashing; preserve earlier attempts",
    }
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUCLEO_KERNEL_CACHE": str(root / "layernorm_cache"),
        "TORCH_EXTENSIONS_DIR": str(root / "torch_extensions"),
        "PYTHONPATH": str(root / "nucleo_source"),
    }
    env.pop("NUCLEO_DATA_ROOT", None)

    def run(label: str, command: list[str], bound: int) -> None:
        limit = min(start + 420, time.perf_counter() + bound)
        record: dict[str, Any] = {
            "name": label,
            "argv": command,
            "timeout_seconds": bound,
            "ram_before": memory(),
            "maximum_rss_bytes": 0,
            "observed_vmhwm_bytes": 0,
            "minimum_mem_available_bytes": 2**63,
            "samples": 0,
            "sample_interval_seconds": 0.25,
        }
        receipt["commands"].append(record)
        if label == "cpu_feature_preflight":
            record["ram_admission_bytes"] = 16_000_000_000
            if record["ram_before"]["MemAvailable"] < record["ram_admission_bytes"]:
                raise RuntimeError(
                    "CPU feature tree requires 16GB available for 5GB logical data plus construction, hashing, and reserve"
                )
        tick = time.perf_counter()
        print(
            json.dumps(
                {
                    "step": label,
                    "utc": utc(),
                    "ram_available": record["ram_before"]["MemAvailable"],
                }
            ),
            flush=True,
        )
        with (
            (args.output / (label + ".stdout.log")).open("w") as out,
            (args.output / (label + ".stderr.log")).open("w") as err,
        ):
            child = subprocess.Popen(
                command,
                cwd=root / "nucleo_source",
                env=env,
                stdout=out,
                stderr=err,
                start_new_session=True,
            )
            try:
                while child.poll() is None:
                    if time.perf_counter() >= limit:
                        raise TimeoutError(label + " deadline exceeded")
                    try:
                        values = {
                            key: value.strip()
                            for line in Path(f"/proc/{child.pid}/status")
                            .read_text()
                            .splitlines()
                            for key, value in [line.split(":", 1)]
                        }
                        record["maximum_rss_bytes"] = max(
                            record["maximum_rss_bytes"],
                            int(values.get("VmRSS", "0 kB").split()[0]) * 1024,
                        )
                        record["observed_vmhwm_bytes"] = max(
                            record["observed_vmhwm_bytes"],
                            int(values.get("VmHWM", "0 kB").split()[0]) * 1024,
                        )
                        record["minimum_mem_available_bytes"] = min(
                            record["minimum_mem_available_bytes"],
                            memory()["MemAvailable"],
                        )
                        record["samples"] += 1
                    except FileNotFoundError:
                        pass
                    time.sleep(0.25)
                record["returncode"] = child.returncode
                if child.returncode:
                    raise RuntimeError(label + " failed; see retained logs")
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, 9)
                    child.wait()
                record["seconds"] = time.perf_counter() - tick
                record["ram_after"] = memory()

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
            pins = json.loads((root / "preflight_staging.json").read_text())["files"]
            for name, expected in pins.items():
                if sha(root / name) != expected:
                    raise ValueError("Preflight source changed: " + name)
            receipt["source_pins"] = pins
            ccd = json.loads((root / "ccd_assets.json").read_text())
            expected_ccd = {
                "components.v20240608.cif": "7240b17369ccfbbcc86e2d02dc8c9db59f46c32e0420f58889c6c121c60bfef0",
                "components.v20240608.cif.rdkit_mol.pkl": "2d6caced2d26c62015115a1d0a50f4106755a300e0c2a2d2b5c101c9038dcbcd",
            }
            for name, expected in expected_ccd.items():
                if sha(Path(ccd["files"][name]["path"])) != expected:
                    raise ValueError("CCD hash mismatch")
            receipt["ccd_verified"] = expected_ccd
            python = root / ".venv/bin/python"
            run(
                "feature_bundle_regression",
                [str(python), "-B", str(root.parent / "test_feature_bundle.py")],
                60,
            )
            command = json.loads((root / "capture_plan.v3.json").read_text())["command"]
            for option, value in {
                "--mode": "cpu-features",
                "--output": str(args.output / "cpu_features"),
                "--dump_dir": str(args.output / "driver_logs"),
            }.items():
                command[command.index(option) + 1] = value
            run("cpu_feature_preflight", command, 300)
            receipt["cpu_preflight_sha256"] = sha(
                args.output / "cpu_features/cpu_preflight.json"
            )
            receipt["status"] = "regression_and_actual_cpu_features_ready"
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
