"""Run CUDA kernel tests or focused Compute Sanitizer checks under the Dell guard."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import Guard, run, sha, stop  # noqa: E402


def check(build: str, test: str, prefix: str, tool: str) -> None:
    study = Path(os.environ["STUDY"])
    parent = Path(os.environ["VALIDATION"])
    exe = (Path(build) / ("test-" + test)).resolve(strict=True)
    cmd = [str(exe)]
    if tool != "none":
        # Split at 130 tokens exercises reuse of the first warp's tile. Skip two
        # arms x eight modes per length, plus six timed sizes with 20 x 129 calls.
        # Grid at 129 tokens tests the tail of a five-sample block after all
        # single-sample sizes. Count only launches of the named kernel.
        if test == "split":
            kernel, skip, count = "flashSplitHalf", 129 * 16 + 6 * 20 * 129, 16
        else:
            kernel, skip, count = "flashGridHalf", (192 + 129 - 32) * 4, 4
        cmd = [
            str(Path(os.environ["CUDA_HOME"]) / "bin/compute-sanitizer"),
            "--tool",
            tool,
            "--error-exitcode",
            "91",
            "--kernel-name",
            "kns=" + kernel,
            "--launch-skip",
            str(skip),
            "--launch-count",
            str(count),
            *cmd,
        ]
    dest = Path("results") / f"{prefix}-{test}-{tool}"
    dest.mkdir()
    pauses = [d / "PAUSED" for d in (study, parent, parent / "impl135", Path.cwd())]
    with (study / "dell_xps/gpu_cycle.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard = Guard(pauses, exe if tool != "none" else None)
        receipt: dict[str, Any] = {"binary": sha(exe), "command": cmd}
        try:
            receipt["wall_s"] = run(cmd, dest, guard, 600)
            output = (dest / "log").read_text()
            wanted = {"split": 1536, "compact": 1090, "conditioning": 1032}[test]
            if f"{wanted} exact comparisons" not in output:
                raise ValueError(f"Incomplete test output in {dest}/log")
            if tool != "none":
                if guard.child_pid is None:
                    raise ValueError(
                        "Compute Sanitizer child was never seen on the GPU"
                    )
                summary = "0 hazards" if tool == "racecheck" else "0 errors"
                if (
                    summary not in output
                    or "No kernels" in output
                    or "WARNING" in output
                ):
                    raise ValueError(f"Check sanitizer results in {dest}/log")
            print(dest, output.strip().splitlines()[-1], flush=True)
        except BaseException as exc:
            receipt["error"] = repr(exc)
            raise
        finally:
            receipt["guard"] = guard.report()
            guard.nv.nvmlShutdown()
            (dest / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build")
    p.add_argument("prefix")
    p.add_argument(
        "--tool", choices=("none", "memcheck", "racecheck", "synccheck"), default="none"
    )
    p.add_argument(
        "--test", choices=("split", "compact", "conditioning", "all"), default="all"
    )
    args = p.parse_args()
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop)
    kinds = ["split", "compact"]
    if args.tool == "none":
        kinds.append("conditioning")
    if args.test != "all":
        if args.test not in kinds:
            p.error("Focused sanitizer probes exercise only the attention kernels")
        kinds = [args.test]
    for kind in kinds:
        check(args.build, kind, args.prefix, args.tool)
