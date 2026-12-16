"""Bounded C19 N128 denoiser comparison; no outer NVML sampling during work."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import FrameType
from typing import Any

ROOT = Path(__file__).resolve().parent
CELL_SECONDS = 1200
OUTER_SECONDS = 1400
HELPER_SHA = "cf442445dea8d26a6a07a19040ad4e64d1c3c8c0537453991a738b51624ae1bd"
ENTRY_SHA = "98e61fa23a772c010e97db8bec9b0764fb41cd75d4ca2f9883fe244dadfa2f10"
BUILD_SHA = "667f304969d23b2211e62584543ea5188984056b5b9401f38dcb3549972fc635"
SCRIPT = "../../native_port/compare_denoiser_v2.py"
ARMS = ("original_captured_cache", "original_uncached", "native_uncached")
METRICS = (
    "original_cached_vs_uncached",
    "original_uncached_vs_native",
    "original_captured_cache_vs_native",
)


def require(value: bool, message: str) -> None:
    if not value:
        raise RuntimeError(message)


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_manifest(manifest: dict[str, Any]) -> None:
    require(
        manifest["output"] == "export_compare_attempt02", "Use the new fixed comparison attempt"
    )
    require(manifest["cell_timeout_seconds"] == CELL_SECONDS, "Comparison cell bound changed")
    require(0 < manifest["max_seconds"] <= OUTER_SECONDS, "Invalid controller deadline")
    require(
        isinstance(manifest["files"], dict) and manifest["files"].get(SCRIPT) == HELPER_SHA,
        "Frozen comparison helper pin required",
    )
    cells = manifest["cells"]
    require(isinstance(cells, list) and len(cells) == 1, "Admit one N128 comparison only")
    cell = cells[0]
    require(
        cell["script"] == SCRIPT and not cell.get("requires", []), "Unexpected worker/dependency"
    )
    require(
        isinstance(cell["id"], str)
        and bool(cell["id"])
        and "/" not in cell["id"]
        and cell["id"] not in {".", ".."},
        "Invalid cell id",
    )
    args = cell["arguments"]
    require(
        isinstance(args, list)
        and len(args) > 0
        and all(isinstance(item, str) for item in args)
        and args[0] == "compare"
        and len(args) % 2 == 1,
        "Invalid comparison options",
    )
    pairs = dict(zip(args[1::2], args[2::2], strict=True))
    expected = {
        "--source",
        "--tokens",
        "--entry",
        "--entry-sha256",
        "--library",
        "--build-receipt",
        "--build-sha256",
        "--weights",
        "--index",
    }
    require(len(pairs) * 2 + 1 == len(args) and set(pairs) == expected, "Worker options changed")
    require(pairs["--tokens"] == "128", "N256 is not admitted")
    require(
        pairs["--entry-sha256"] == ENTRY_SHA and pairs["--build-sha256"] == BUILD_SHA,
        "Verified capture/build identity changed",
    )


def classify(data: dict[str, Any], code: int) -> str:
    """A complete strict failure is a diagnostic, never timing eligibility."""
    try:
        require(
            data["schema"] == "nucleo_denoiser_compare_v1" and data["helper_sha256"] == HELPER_SHA,
            "Result source/schema changed",
        )
        require(
            data["arguments"]["tokens"] == 128
            and data["limits"] == {"relative_rms": 1e-4, "scaled_max": 1e-3},
            "Scope/threshold changed",
        )
        require(data["entry_provenance"]["receipt_sha256"] == ENTRY_SHA, "Entry receipt changed")
        require(data["native_build"]["receipt_sha256"] == BUILD_SHA, "Native build receipt changed")
        guard = data["device_guard"]
        require(
            guard["failure"] is None
            and guard["other_compute_pids"] == []
            and guard["required_free_bytes"] == 1 << 30
            and guard["minimum_observed_free_bytes"] >= 1 << 30
            and guard["samples"] > 0,
            "Residency guard failed",
        )
        for name in ("construction_and_operand_proof", "post_warm_operand_proof"):
            proof = data[name]
            require(
                proof["all_bitwise_equal"] is True and proof["canonical_count"] == 737,
                "Canonical operand proof incomplete",
            )
            for group, count in (
                ("canonical_records", 737),
                ("gathers", 11),
                ("derived_copies_and_pair_folds", 8),
            ):
                rows = proof[group]
                require(
                    len(rows) == count and all(row["bitwise_equal"] is True for row in rows),
                    "Retained operand/gather audit failed",
                )
        require(
            data["boundaries"]["count"] == 36
            and data["boundaries"]["observed_vs_plain_bitwise_equal"] is True,
            "Observation control incomplete",
        )
        panels = data["panels"]
        require(
            [row["panel"] for row in panels]
            == ["original", "changed_coordinates", "changed_sigma", "original_reset"],
            "Incomplete output panels",
        )
        flags = []
        for row in panels:
            for metric in METRICS:
                require(type(row[metric]["passed"]) is bool, "Invalid numerical outcome")
                flags.append(row[metric]["passed"])
            if row["panel"] != "original":
                suffix = (
                    "_reset_bitwise" if row["panel"] == "original_reset" else "_changed_differs"
                )
                require(
                    all(row["controls"][arm + suffix] is True for arm in ARMS),
                    "Changed/reset control failed",
                )
        native = data["native_final"]
        require(
            native["wh_count"] == 0
            and native["warmed"] == 1
            and native["preparation_calls"] == 2 * native["warm_calls"] + native["step_calls"],
            "Native preparation/precision changed",
        )
        if code == 1 and data["status"] == "numerical_failure":
            require(
                data["equivalent"] is False
                and not all(flags)
                and data.get("timings") == []
                and data.get("trace") in (None, {}),
                "Strict failure carried timing work",
            )
            return "numerical_failure"
        require(
            code == 0
            and data["status"] == "completed"
            and data["equivalent"] is True
            and all(flags),
            "Incomplete successful comparison",
        )
        require(
            data["trace"]["passed"] is True and len(data["trace"]["ranges"]) == 2,
            "Transfer-free trace gate failed",
        )
        require(len(data["timings"]) == 6, "Incomplete paired timings")
        expected_checks = ["before_trace", "after_trace"]
        for index, row in enumerate(data["timings"]):
            expected_order = ["original_uncached", "native_uncached"]
            if index % 2:
                expected_order.reverse()
            require(
                row["round"] == index and row["order"] == expected_order,
                "Paired timing order changed",
            )
            for metric in ("gpu_ms", "wall_ms"):
                require(
                    set(row[metric]) == set(expected_order)
                    and all(
                        type(value) in (int, float) and math.isfinite(value) and value > 0
                        for value in row[metric].values()
                    ),
                    "Invalid timing values",
                )
            for arm in expected_order:
                expected_checks += ["before_timing_" + arm, "after_timing_" + arm]
        require(
            [row["label"] for row in data["resource_checks"]] == expected_checks,
            "Incomplete resource checks",
        )
        frozen = data["frozen_resources"]
        require(
            frozen["allocator"]["num_alloc_retries"] == 0 and frozen["allocator"]["num_ooms"] == 0,
            "Allocator retry/OOM occurred",
        )
        for row in data["resource_checks"]:
            require(
                row["allocator"] == frozen["allocator"]
                and all(row["native"][key] == value for key, value in frozen["native"].items()),
                "Warmed resource token changed",
            )
        return "equivalent"
    except (
        AttributeError,
        IndexError,
        KeyError,
        OverflowError,
        TypeError,
        ValueError,
        RuntimeError,
    ):
        return "failed"


def stop_child(child: subprocess.Popen[bytes]) -> None:
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)
        except ProcessLookupError:
            child.wait(timeout=10)


def bounded_worker(argv: list[str], log: Any, seconds: float) -> tuple[int, dict[str, Any]]:
    # Read NVML once before launching. The harness owns its 50ms guard through
    # initialization and timing. No external NVML activity overlaps a worker.
    import pynvml

    pynvml.nvmlInit()
    try:
        require(pynvml.nvmlDeviceGetCount() == 1, "Single GPU required")
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        require(not pynvml.nvmlDeviceGetComputeRunningProcesses(handle), "GPU occupied")
        initial = int(pynvml.nvmlDeviceGetMemoryInfo(handle).free)
        require(initial >= 3 * (1 << 30), "Insufficient initial headroom")
    finally:
        pynvml.nvmlShutdown()
    child: subprocess.Popen[bytes] | None = None
    failure: str | None = None
    try:
        child = subprocess.Popen(
            argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        start = time.monotonic()
        while child.poll() is None:
            if (ROOT / "PAUSED").exists() or (ROOT.parents[1] / "PAUSED").exists():
                failure = "Pause requested"
            elif time.monotonic() - start > seconds:
                failure = "Worker timeout"
            if failure:
                stop_child(child)
                break
            time.sleep(0.25)
        code = child.wait()
        return (code if failure is None else 124), {
            "initial_free_bytes": initial,
            "required_initial_free_bytes": 3 * (1 << 30),
            "outer_nvml_samples_during_worker": 0,
            "failure": failure,
            "measurement_guard": "Worker DeviceGuard covers allocation and all measured work",
            "supervisor_scope": "Pause, deadline and process polling only after launch",
        }
    finally:
        if child is not None:
            stop_child(child)


def interrupted(number: int, _frame: FrameType | None) -> None:
    raise InterruptedError(f"Controller received signal {number}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-manifest", type=Path)
    args = parser.parse_args()
    if args.check_manifest is not None:
        validate_manifest(json.loads(args.check_manifest.read_text()))
        print(
            json.dumps(
                {"status": "validated_no_launch", "tokens": 128, "cell_seconds": CELL_SECONDS}
            )
        )
        return 0
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    with (ROOT.parents[1] / "dell_xps/gpu_cycle.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(
            not (ROOT / "PAUSED").exists() and not (ROOT.parents[1] / "PAUSED").exists(), "Paused"
        )
        manifest_path = ROOT / "compare_manifest.v2.json"
        manifest = json.loads(manifest_path.read_text())
        validate_manifest(manifest)
        for name, expected in manifest["files"].items():
            require(sha(ROOT / name) == expected, "Input/source changed: " + name)
        output = ROOT / manifest["output"]
        output.mkdir(exist_ok=False)
        operations = output / "operations"
        operations.mkdir()
        for name in manifest["files"]:
            source = ROOT / name
            if source.parent == ROOT and source.suffix in {".py", ".cu", ".cuh", ".json"}:
                shutil.copy2(source, operations / source.name)
        shutil.copy2(manifest_path, operations / "compare_manifest.v2.json")
        save(
            output / "started.json",
            {"at": time.time(), "pid": os.getpid(), "manifest_sha256": sha(manifest_path)},
        )
        started = time.monotonic()
        rows = []
        for cell in manifest["cells"]:
            argv = [
                sys.executable,
                "-B",
                str(ROOT / cell["script"]),
                *cell["arguments"],
                "--output",
                str(output / cell["id"]),
            ]
            error = None
            before = time.monotonic()
            with (output / (cell["id"] + ".log")).open("w") as log:
                try:
                    require(
                        time.monotonic() - started < manifest["max_seconds"], "Controller deadline"
                    )
                    code, admission = bounded_worker(argv, log, CELL_SECONDS)
                except Exception as exc:
                    code, admission = 1, {"failure": type(exc).__name__ + ": " + str(exc)}
            result_path = output / cell["id"] / "result.json"
            try:
                data = json.loads(result_path.read_text()) if result_path.exists() else {}
                require(isinstance(data, dict), "Worker result is not an object")
            except (OSError, ValueError, RuntimeError) as exc:
                data, error = {}, "Unreadable result: " + str(exc)
            outcome = classify(data, code)
            if admission.get("failure") is not None:
                outcome = "failed"
            row = {
                "id": cell["id"],
                "argv": argv,
                "exit_code": code,
                "seconds": time.monotonic() - before,
                "status": "completed" if outcome != "failed" else "failed",
                "outcome": outcome,
                "equivalent": outcome == "equivalent",
                "worker_status": data.get("status", "missing"),
                "admission": admission,
                "timing_pairs": len(data["timings"])
                if isinstance(data.get("timings"), list)
                else 0,
                "error": error or data.get("error"),
            }
            rows.append(row)
            save(output / "progress.json", rows)
        completed = sum(row["status"] == "completed" for row in rows)
        save(
            output / "summary.json",
            {
                "completed_diagnostics": completed,
                "expected": len(rows),
                "equivalent": all(row["equivalent"] for row in rows),
                "cells": rows,
            },
        )
        save(
            output / "terminal.json",
            {
                "status": "completed" if completed == len(rows) else "partial",
                "files": {
                    str(path.relative_to(output)): {
                        "sha256": sha(path),
                        "bytes": path.stat().st_size,
                    }
                    for path in output.rglob("*")
                    if path.is_file()
                },
            },
        )
        print(
            json.dumps(
                {"completed_diagnostics": completed, "expected": len(rows), "output": str(output)}
            )
        )
        return 0 if completed == len(rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
