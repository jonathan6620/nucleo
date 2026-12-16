"""CPU-only C19 cleanup regression: fake NVML, real isolated process groups."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import FrameType, SimpleNamespace
from typing import Any


def save(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def wait_for(path: Path, seconds: float = 5) -> dict[str, Any]:
    until = time.monotonic() + seconds
    while not path.exists():
        if time.monotonic() >= until:
            raise TimeoutError(str(path))
        time.sleep(0.01)
    result: dict[str, Any] = json.loads(path.read_text())
    return result


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def stop_owned(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait(timeout=5)


def child(root: Path) -> None:
    grandchild = subprocess.Popen(
        [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "--role",
            "grandchild",
            "--root",
            str(root),
        ]
    )

    def terminate(_number: int, _frame: FrameType | None) -> None:
        # Only the controller's process-group signal terminates the grandchild.
        # Reap it before this child exits so the test also detects group leaks.
        code = grandchild.wait(timeout=3)
        save(root / "grandchild_reaped.json", {"pid": grandchild.pid, "returncode": code})
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    wait_for(root / "grandchild.json")
    save(
        root / "child.json",
        {"pid": os.getpid(), "group": os.getpgrp(), "grandchild": grandchild.pid},
    )
    while True:
        time.sleep(1)


def controller(driver_path: Path, root: Path, scenario: str) -> int:
    calls = 0
    shutdown = False

    def memory(_handle: int) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        if calls > 1:
            wait_for(root / "child.json")
            save(root / "monitor_ready.json", {"ready": True})
            if scenario == "nvml_exception":
                raise RuntimeError("Injected NVML sampling error")
        return SimpleNamespace(free=6 * (1 << 30))

    def finish() -> None:
        nonlocal shutdown
        shutdown = True

    fake: Any = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=finish,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda _index: 0,
        nvmlDeviceGetComputeRunningProcesses=lambda _handle: [],
        nvmlDeviceGetMemoryInfo=memory,
    )
    sys.modules["pynvml"] = fake
    spec = importlib.util.spec_from_file_location("c19_driver_under_test", driver_path)
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    # Exactly the handlers installed by the production controller main().
    signal.signal(signal.SIGTERM, driver.interrupted)
    signal.signal(signal.SIGINT, driver.interrupted)
    result: dict[str, Any] = {"scenario": scenario}
    with (root / "child.log").open("w") as log:
        try:
            code, guard = driver.bounded_worker(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--role",
                    "child",
                    "--root",
                    str(root),
                ],
                log,
                0.1 if scenario == "timeout" else 20,
            )
            result.update({"returncode": code, "guard": guard})
        except Exception as exc:
            result.update({"exception": type(exc).__name__, "message": str(exc)})
    pid = int(wait_for(root / "child.json")["pid"])
    try:
        os.waitpid(pid, os.WNOHANG)
        reaped = False
    except ChildProcessError:
        reaped = True
    result.update(
        {
            "direct_child_reaped_by_driver": reaped,
            "nvml_shutdown": shutdown,
            "torch_imported": "torch" in sys.modules,
        }
    )
    save(root / "controller_result.json", result)
    return 0


def run(driver: Path, output: Path) -> None:
    assert not output.exists()
    driver_source = driver.read_text()
    assert "signal.signal(signal.SIGTERM, interrupted)" in driver_source
    assert "signal.signal(signal.SIGINT, interrupted)" in driver_source
    records = []
    canary = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    try:
        with tempfile.TemporaryDirectory(prefix="nucleo-c19-cleanup-") as directory:
            for scenario in ("timeout", "nvml_exception", "outer_sigterm"):
                root = Path(directory) / scenario
                root.mkdir()
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        str(Path(__file__).resolve()),
                        "--role",
                        "controller",
                        "--driver",
                        str(driver),
                        "--root",
                        str(root),
                        "--scenario",
                        scenario,
                    ],
                    start_new_session=True,
                )
                try:
                    metadata = wait_for(root / "child.json")
                    grandchild = wait_for(root / "grandchild.json")
                    assert metadata["group"] == metadata["pid"] == grandchild["group"]
                    if scenario == "outer_sigterm":
                        wait_for(root / "monitor_ready.json")
                        os.kill(process.pid, signal.SIGTERM)
                    assert process.wait(timeout=12) == 0
                    record = wait_for(root / "controller_result.json")
                    assert record["direct_child_reaped_by_driver"] and record["nvml_shutdown"]
                    assert not record["torch_imported"]
                    assert not alive(int(metadata["pid"])) and not alive(int(grandchild["pid"]))
                    reaped = wait_for(root / "grandchild_reaped.json")
                    assert reaped["returncode"] == -signal.SIGTERM
                    assert canary.poll() is None and alive(canary.pid)
                    if scenario == "timeout":
                        assert record["returncode"] == 124
                        assert record["guard"]["failure"] == "Worker timeout"
                    elif scenario == "nvml_exception":
                        assert record["exception"] == "RuntimeError"
                        assert record["message"] == "Injected NVML sampling error"
                    else:
                        assert record["exception"] == "InterruptedError"
                    record.update(
                        {
                            "passed": True,
                            "child_and_grandchild_gone": True,
                            "grandchild_reaped_by_child": True,
                            "unrelated_canary_alive": True,
                        }
                    )
                    records.append(record)
                finally:
                    stop_owned(process)
                    # A failed test may leave its own child group; never target other PIDs.
                    if (root / "child.json").exists():
                        owned = int(json.loads((root / "child.json").read_text())["pid"])
                        try:
                            os.killpg(owned, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
    finally:
        stop_owned(canary)
    save(
        output,
        {
            "schema": "nucleo_c19_cleanup_cpu_test_v1",
            "passed": True,
            "driver_sha256": hashlib.sha256(driver.read_bytes()).hexdigest(),
            "test_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "command": [sys.executable, *sys.argv],
            "cwd": str(Path.cwd()),
            "python_version": sys.version,
            "real_nvml_used": False,
            "torch_imported": "torch" in sys.modules,
            "gpu_or_dell_work": False,
            "cases": records,
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--role", choices=("test", "controller", "child", "grandchild"), default="test"
    )
    parser.add_argument("--driver", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scenario", default="")
    args = parser.parse_args()
    if args.role == "grandchild":
        save(args.root / "grandchild.json", {"pid": os.getpid(), "group": os.getpgrp()})
        time.sleep(60)
    elif args.role == "child":
        child(args.root)
    elif args.role == "controller":
        return controller(args.driver, args.root, args.scenario)
    else:
        run(args.driver.resolve(), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
