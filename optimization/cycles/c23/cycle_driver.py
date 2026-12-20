"""Use the C20 locked controller and NVML guard for original-only controls."""

import importlib
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def validate_manifest(manifest: dict[str, Any]) -> None:
    assert manifest["output"] == "export_attempt01"
    assert manifest["max_seconds"] == 1120 and manifest["cell_timeout_seconds"] == 960
    (cell,) = manifest["cells"]
    assert cell["id"] == "n128" and cell["script"] == "repeat.py"
    assert (
        cell["script"] in manifest["files"] and "cycle_driver.py" in manifest["files"]
    )
    args = cell["arguments"]
    assert args.count("--tokens") == 1 and args[args.index("--tokens") + 1] == "128"


def success(data: dict[str, Any], code: int) -> bool:
    return (
        code == 0
        and data.get("status") == "repeatable"
        and data.get("tokens") == 128
        and len(data.get("panels", [])) >= 2
        and all(row.get("passed") is True for row in data["panels"])
    )


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT.parent / "c20"))
    driver: Any = importlib.import_module("cycle_driver")
    driver.ROOT = ROOT
    driver.validate_manifest = validate_manifest
    driver.success = success
    raise SystemExit(driver.main())
