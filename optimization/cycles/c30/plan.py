"""Compare both gates fused against a fresh input-only C29 replay."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

PARENT = Path(__file__).resolve().parents[1] / "c29"


def load_plan() -> Any:
    source = PARENT / "plan.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == (
        "5e87e68a79758d68cfe0f3efb8b156ccf50c8784cfcadc62dc12e929fe54736b"
    )
    spec = importlib.util.spec_from_file_location("c29_plan", source)
    assert spec and spec.loader
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    return base


def controller(source: str) -> str:
    return str(load_plan().controller(source))


def prepare(folder: Path) -> dict[str, Any]:
    base = load_plan()
    manifest: dict[str, Any] = base.prepare(folder)
    ref = PARENT / "manifest.json"
    assert (
        base.digest(ref)
        == "fdd14eecc286db154dc45c1f238f6362f7d4019ec2c158bee1b239fc35584b08"
    )
    prior = json.loads(ref.read_text())
    for name, digest in prior["files"].items():
        if not name.startswith("../"):
            manifest["files"]["../c29/" + name] = digest
    for cell in manifest["cells"]:
        cell["requires"] = [
            name.replace("tiled_", "input_") for name in cell.get("requires", [])
        ]
        if cell["id"].startswith("tiled_"):
            cell["id"] = cell["id"].replace("tiled_", "input_")
            cell["script"] = "../c29/fused.py"
            for j in (1, 3):
                cell["arguments"][j] = cell["arguments"][j].replace(
                    "../c25/", "../c29/"
                )
            cell["arguments"][5] = prior["files"]["build_receipts/attempt01/build.json"]
    return manifest
