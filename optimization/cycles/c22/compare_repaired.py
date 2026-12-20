"""Run the C16 untapped shape and residency protocol with the verified C21 binary."""

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any

CYCLES = Path(__file__).resolve().parents[1]


def main() -> int:
    sys.path[:0] = [str(CYCLES / name) for name in ("c16", "c21")]
    harness: Any = importlib.import_module("compare_triangle")
    candidate = importlib.import_module("compare_sigmoid")

    def verify(args: argparse.Namespace, report: dict[str, Any]) -> str:
        report["schema"] = "nucleo_c22_repaired_triangle_shapes_v1"
        report["wrapper_sha256"] = harness.digest(Path(__file__))
        return str(candidate.verify_build(args, report))

    # Only the receipt schema and build verification differ from C16.
    harness.verify_build = verify
    return int(harness.main())


if __name__ == "__main__":
    raise SystemExit(main())
