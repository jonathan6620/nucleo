"""Extend the frozen C29 build and verification with a fused output gate."""

from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
C29 = ROOT.parent / "c29"
BUILDER = "c73ed7a82fbc172977c1781fec06be4ea811540273eb14ee62653c165707b7fa"
KERNEL = "4ae629faa4b2175d2e91ee3f9cbef021d3ef12b670f8f937c9a085dcd1537f51"


def output_loop(source: str, tapped: bool) -> str:
    start = source.index("    project(y, w.output_projection")
    end = source.index("\n", source.index('"output gate/residual launch");', start))
    old = source[start:end]
    if old.count("project(") != 2 or ("gatedResidualTap<<<" in old) != tapped:
        raise ValueError("Unexpected output path")
    tap = ", c17_triangle::state.output[5]" if tapped else ""
    source = (
        source[:start]
        + f"    fused::launchOutput(y, x, w, z, first, count{tap});"
        + source[end:]
    )
    for slot, name in [(5, "p"), (6, "g")]:
        # Keep the original preparation and allocation tokens in this experiment.
        line = (
            f"  auto* {name} = static_cast<float*>(state.resources[{slot}].pointer);\n"
        )
        if source.count(line) != 1:
            raise ValueError("Projection scratch binding changed")
        source = source.replace(line, "")
    return source


def main() -> int:
    for name, expected in (("fused.py", BUILDER), ("fused.cuh", KERNEL)):
        if hashlib.sha256((C29 / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed C29 source")
    sys.path.insert(0, str(C29))
    base: Any = importlib.import_module("fused")
    input_patch, prepare, verify = base.patch, base.prepare, base.verify

    def patch(header: str, taps: str) -> tuple[str, str]:
        header, taps = input_patch(header, taps)
        start = header.index("__global__ void gatedResidual(")
        end = header.index("inline void contract(", start)
        header = header[:start] + (ROOT / "fused.cuh").read_text() + "\n" + header[end:]
        taps = taps[taps.index("inline void runTapped(") :]
        return output_loop(header, False), output_loop(taps, True)

    def prepare_both(out: Path, write: bool) -> dict[str, Any]:
        receipt: dict[str, Any] = prepare(out, write)
        receipt.update(
            input_builder=BUILDER,
            input_kernel=KERNEL,
            builder=base.sha(Path(__file__)),
            kernel=base.sha(ROOT / "fused.cuh"),
        )
        return receipt

    def verify_both(args: Any, report: dict[str, Any]) -> str:
        binary = str(verify(args, report))
        report["candidate"] = ROOT.name
        return binary

    # C29 applies these same transforms at build time and on every replay.
    base.patch = patch
    base.prepare = prepare_both
    base.verify = verify_both
    return int(base.main())


if __name__ == "__main__":
    raise SystemExit(main())
