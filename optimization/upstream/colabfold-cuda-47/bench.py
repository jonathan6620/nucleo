"""Run a native cf-af3 job or batch on the isolated single-GPU Linux laptop."""

from __future__ import annotations

import argparse
import ctypes as c
import fcntl
import hashlib
import json
import os
import select
import shlex
import signal
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Memory(c.Structure):
    _fields_ = [(key, c.c_ulonglong) for key in ("total", "free", "used")]


class Compute(c.Structure):
    _fields_ = [
        ("pid", c.c_uint),
        ("memory", c.c_ulonglong),
        ("gpu", c.c_uint),
        ("instance", c.c_uint),
    ]


def check(code: int) -> None:
    if code != 0:
        raise RuntimeError(f"NVML error {code}")


class Guard:
    def __init__(self, pause: list[Path], checked_child: Path | None = None):
        self.pause = pause
        # Under Compute Sanitizer only the named child in its new process group
        # may use the card. An ordinary run accepts just the launched PID.
        self.checked_child = checked_child
        self.child_pid: int | None = None
        self.exiting_samples = 0
        self.ac = list(Path("/sys/class/power_supply").glob("AC*/online"))
        self.nv = c.CDLL("libnvidia-ml.so.1")
        check(self.nv.nvmlInit_v2())
        devices = c.c_uint()
        check(self.nv.nvmlDeviceGetCount_v2(c.byref(devices)))
        if devices.value != 1:
            raise RuntimeError("Expected a single GPU")
        self.dev = c.c_void_p()
        check(self.nv.nvmlDeviceGetHandleByIndex_v2(0, c.byref(self.dev)))
        self.free: list[int] = []
        self.clocks: list[int] = []
        self.temp: list[int] = []
        self.maps = 0

    def owns_child(self, leader: int, other: int) -> bool:
        """Recognize one verified sanitizer child, including driver teardown."""
        if self.checked_child is None or self.child_pid not in (None, other):
            return False
        try:
            if os.getpgid(other) != leader:
                return False
            actual = Path(f"/proc/{other}/exe").readlink()
        except (FileNotFoundError, ProcessLookupError):
            # NVML can still list a departing child after Linux removes its
            # executable link. An unseen PID can never qualify this way.
            if other != self.child_pid:
                return False
            self.exiting_samples += 1
            return True
        if actual != self.checked_child:
            return False
        self.child_pid = other
        return True

    def sample(self, pid: int | None = None) -> None:
        if any(p.exists() for p in self.pause):
            raise RuntimeError("PAUSED")
        if not any(p.read_text().strip() == "1" for p in self.ac):
            raise RuntimeError("AC power required")
        mem = Memory()
        check(self.nv.nvmlDeviceGetMemoryInfo(self.dev, c.byref(mem)))
        self.free.append(mem.free >> 20)
        if self.free[-1] < (3072 if pid is None else 1024):
            raise RuntimeError(f"Free GPU memory fell to {self.free[-1]} MiB")
        procs = (Compute * 64)()
        count = c.c_uint(len(procs))
        check(
            self.nv.nvmlDeviceGetComputeRunningProcesses_v3(
                self.dev, c.byref(count), procs
            )
        )
        inspect_pid = pid
        for i in range(count.value):
            other = procs[i].pid
            if other == pid:
                continue
            if pid is None or not self.owns_child(pid, other):
                raise RuntimeError(f"Other GPU compute process observed (PID {other})")
            inspect_pid = other
        clock, temp = c.c_uint(), c.c_uint()
        check(self.nv.nvmlDeviceGetClockInfo(self.dev, 0, c.byref(clock)))
        check(self.nv.nvmlDeviceGetTemperature(self.dev, 0, c.byref(temp)))
        self.clocks.append(clock.value)
        self.temp.append(temp.value)
        if inspect_pid and len(self.free) % 10 == 2:
            try:
                maps = Path(f"/proc/{inspect_pid}/maps").read_text().lower()
            except (FileNotFoundError, ProcessLookupError):
                return
            if any(
                word in maps for word in ("libpython", "libtorch", "/site-packages/")
            ):
                raise RuntimeError("Unexpected Python or Torch mapping")
            self.maps += int(bool(maps))

    def report(self) -> dict[str, int | float | None]:
        return dict(
            min_free_mib=min(self.free, default=None),
            max_temp_c=max(self.temp, default=None),
            median_mhz=statistics.median(self.clocks) if self.clocks else None,
            samples=len(self.free),
            maps_checked=self.maps,
            checked_child=int(self.child_pid is not None),
            exiting_samples=self.exiting_samples,
        )


def run(cmd: list[str], dest: Path, guard: Guard, timeout: int) -> float:
    env = {
        "HOME": os.environ["HOME"],
        "PATH": "/usr/bin:/bin",
        "LD_LIBRARY_PATH": os.environ["CUDA_HOME"] + "/lib64",
    }
    with (dest / "log").open("xb") as log:
        guard.sample()
        start = time.monotonic()
        with subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        ) as proc:
            try:
                fd = os.pidfd_open(proc.pid)
                try:
                    while not select.select([fd], [], [], 0.05)[0]:
                        guard.sample(proc.pid)
                        if time.monotonic() - start > timeout:
                            raise TimeoutError("Native process time limit exceeded")
                finally:
                    os.close(fd)
                code = proc.wait()
                seconds = time.monotonic() - start
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=4)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
            if code:
                raise RuntimeError(f"Native process exit {code}, see {dest}/log")
            guard.sample()
            if not guard.maps:
                raise RuntimeError("No process maps sampled")
            return seconds


def stop(sig: int, frame: object) -> None:
    raise InterruptedError(f"Signal {sig}")


def main(args: argparse.Namespace) -> None:
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop)
    root = Path.cwd()
    dest = root / "results" / args.name
    binary = root / args.build / "cf-af3"
    weights = root / "weights/converted"
    jobs = [root / "inputs" / f"{job}.json" for job in args.jobs.split(",")]
    cmd = [
        str(binary),
        "--model=nucleo1",
        f"--weights={weights}",
        "--defaults",
        f"--steps={args.steps}",
        f"--recycles={args.recycles}",
        f"--samples={args.samples}",
        f"--seed={args.seed}",
        *args.flag,
    ]
    evidence: dict[str, Any] = {
        "command": cmd,
        "binary": sha(binary),
        "jobs": [(j.stem, sha(j)) for j in jobs],
    }
    dest.mkdir()
    lines = []
    for i, job in enumerate(jobs):
        sub = dest / f"{i:02d}-{job.stem}"
        sub.mkdir()
        out = sub / "fold.pdb"
        if len(jobs) == 1:
            cmd.extend([f"--out={out}", f"--job={job}"])
        else:
            lines.append(shlex.join([str(out), f"--job={job}"]))
    if lines:
        batch = dest / "batch.txt"
        batch.write_text("\n".join(lines) + "\n")
        cmd.append(f"--batch={batch}")
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard = Guard([*args.pause, root / "PAUSED"])
        try:
            evidence["wall_s"] = run(cmd, dest, guard, args.timeout)
            for i, job in enumerate(jobs):
                if not (dest / f"{i:02d}-{job.stem}" / "fold.pdb").stat().st_size:
                    raise ValueError("Empty output")
            evidence["outputs"] = {
                str(p.relative_to(dest)): sha(p)
                for p in sorted(dest.glob("*/*"))
                if p.is_file()
            }
        except BaseException as exc:
            evidence["error"] = repr(exc)
            raise
        finally:
            evidence["guard"] = guard.report()
            guard.nv.nvmlShutdown()
            (dest / "receipt.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(
        args.name,
        round(evidence["wall_s"], 3),
        len(evidence["outputs"]),
        evidence["guard"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock", required=True, type=Path)
    p.add_argument("--pause", type=Path, action="append", default=[])
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--recycles", type=int, default=9)
    p.add_argument("--seed", type=int, default=404)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--flag", action="append", default=[])
    p.add_argument("name")
    p.add_argument("build")
    p.add_argument("jobs")
    main(p.parse_args())
