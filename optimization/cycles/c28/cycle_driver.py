"""Keep C20's manifest and full acceptance checks for the controlled worker."""

import importlib
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def main() -> int:
    sys.path.insert(0, str(ROOT.parent / "c20"))
    driver: Any = importlib.import_module("cycle_driver")
    validate = driver.validate_manifest
    success = driver.success

    def validate_control(manifest: dict[str, Any]) -> None:
        (cell,) = manifest["cells"]
        assert cell["script"] == "repeat.py" and "repeat.py" in manifest["files"]
        validate({**manifest, "cells": [{**cell, "script": "compare_transfer.py"}]})

    def accepted(data: dict[str, Any], code: int) -> bool:
        return bool(
            success(data, code)
            and data.get("deterministic_atom_aggregation") is True
            and data.get("scatter_counts", {}).get("[1, 2745, 768]") == 1200
        )

    driver.ROOT = ROOT
    driver.validate_manifest = validate_control
    driver.success = accepted
    return int(driver.main())


if __name__ == "__main__":
    raise SystemExit(main())
