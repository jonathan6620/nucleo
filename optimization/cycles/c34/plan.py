"""Preserve the C19 v2 comparison controller and pin the C26-style wrapper."""

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PARENT = "0ca0e90d27e6aa74a5db15d76e9f5e2daa364eb6881e8ace0cc7ff561d2a7788"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paths(source: str) -> str:
    assert "export_compare_attempt02" in source and "compare_manifest.v2.json" in source
    return source.replace("export_compare_attempt02", "export_attempt01").replace(
        "compare_manifest.v2.json", "manifest.json"
    )


def controller(source: str) -> str:
    result = paths(source).replace(
        'SCRIPT = "../../native_port/compare_denoiser_v2.py"',
        f'''HELPER = "../../native_port/compare_denoiser_v2.py"
SCRIPT = "compare.py"
WORKER_SHA = "{sha(ROOT / "compare.py")}"''',
    )
    result = result.replace(
        'manifest["files"].get(SCRIPT) == HELPER_SHA,',
        """manifest["files"].get(HELPER) == HELPER_SHA
        and manifest["files"].get(SCRIPT) == WORKER_SHA,""",
    )
    result = result.replace(
        'data["helper_sha256"] == HELPER_SHA,',
        """data["helper_sha256"] == HELPER_SHA
            and data["wrapper_sha256"] == WORKER_SHA
            and data["policy"] == "deterministic_atom_to_token"
            and len(data["scatter_shapes"]) == (20 if data["status"] == "completed" else 10),""",
    )
    assert result.count("WORKER_SHA") == 3
    return result


def dispatch(source: str) -> str:
    assert ROOT.name == "c34" and source.count("cycles/c19/") == 2
    result = (
        paths(source)
        .replace("cycles/c19/", "cycles/c34/")
        .replace("compare_driver_v2.py", "cycle_driver.py")
    )
    assert "cycles/c34/cycle_driver.py" in result
    return result


def prepare(folder: Path) -> dict[str, Any]:
    path = folder.parent / "c19/compare_manifest.v2.json"
    assert sha(path) == PARENT
    data: dict[str, Any] = json.loads(path.read_text())
    data["files"] = {
        name if name.startswith("../") else "../c19/" + name: digest
        for name, digest in data["files"].items()
    }
    for source in folder.glob("*.py"):
        data["files"][source.name] = sha(source)
    data["output"] = "export_attempt01"
    (cell,) = data["cells"]
    cell["script"] = "compare.py"
    args = cell["arguments"]
    args[args.index("--entry") + 1] = "../c19/export_capture_attempt01/n128_capture"
    return data
