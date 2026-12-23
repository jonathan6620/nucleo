"""Test the CLI under the existing Dell bench.py process and VRAM guard."""

from __future__ import annotations

import fcntl
import json
import os
import runpy
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

root = Path.cwd()
sys.path.insert(0, str(root / "tools"))
import bench  # noqa: E402

lock, *rest = sys.argv[1:]
index = rest.index("--")
pause = [Path(entry) for entry in rest[:index]]
argv = rest[index + 1 :]
if not sys.flags.isolated or not sys.flags.no_site:
    raise RuntimeError("Run with -IS")

with Path(lock).open("a") as fp:
    fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
    guard = bench.Guard(pause)

    def supervised(
        cmd: list[str], *, cwd: Path, stdout: Any, stderr: int, check: bool
    ) -> None:
        # The CLI has opened an empty log. Send the benchmark's child log there
        # before control returns to the verifications after subprocess.run().
        directory = cwd.resolve()
        target = directory / "guard"
        target.mkdir()
        before = Path.cwd()
        try:
            os.chdir(directory)
            elapsed = bench.run(cmd, target, guard, 900)
            with (target / "guard.json").open("x") as out:
                json.dump(dict(guard=guard.report(), wall_s=elapsed), out)
            print("Native", elapsed, guard.report())
        finally:
            os.chdir(before)
            if (target / "log").exists():
                stdout.write((target / "log").read_bytes())
                stdout.flush()

    try:
        with patch.object(sys, "argv", argv), patch("subprocess.run", supervised):
            runpy.run_path(argv[0], run_name="__main__")
        if "torch" in sys.modules or "numpy" in sys.modules:
            raise RuntimeError("Unexpected dependency")
    finally:
        guard.nv.nvmlShutdown()
