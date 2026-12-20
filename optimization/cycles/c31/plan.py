"""Use C30 as the control for the packed LayerNorm comparison."""

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

C30 = Path(__file__).resolve().parents[1] / "c30"


def parent_plan() -> Any:
    source = C30 / "plan.py"
    assert (
        hashlib.sha256(source.read_bytes()).hexdigest()
        == "36b3c1b99c8a253e1e488f58881865294f9f6630e2c53d5be0a99ab79d059e4b"
    )
    spec = importlib.util.spec_from_file_location("c30_plan", source)
    assert spec and spec.loader
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    return base


def controller(source: str) -> str:
    return str(parent_plan().controller(source))


def prepare(folder: Path) -> dict[str, Any]:
    base = parent_plan()
    manifest: dict[str, Any] = base.prepare(folder)
    source = C30 / "manifest.json"
    assert (
        hashlib.sha256(source.read_bytes()).hexdigest()
        == "441704e182be11fe1179ae7d91993caa8b068d08f9dfc848198462227c037bc5"
    )
    prior = json.loads(source.read_text())
    for name, digest in prior["files"].items():
        if not name.startswith("../"):
            manifest["files"]["../c30/" + name] = digest
    for cell in manifest["cells"]:
        cell["requires"] = [
            name.replace("input_", "control_") for name in cell["requires"]
        ]
        if cell["id"].startswith("input_"):
            cell["id"] = cell["id"].replace("input_", "control_")
            cell["script"] = "../c30/fused.py"
            for j in (1, 3):
                cell["arguments"][j] = cell["arguments"][j].replace(
                    "../c29/", "../c30/"
                )
            cell["arguments"][5] = prior["files"]["build_receipts/attempt01/build.json"]
    return manifest
