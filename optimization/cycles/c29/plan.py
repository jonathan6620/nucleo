"""Derive the Dell experiment from the locked C25 panel, preserving its input pins."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(folder: Path) -> dict[str, Any]:
    parent = folder.parent / "c25"
    manifest = json.loads((parent / "manifest.json").read_text())
    assert (
        digest(parent / "manifest.json")
        == "4465cba1a900c0b44d8b9ebca84e9f5d56e450bb7c2d01ca5e3a2836210967c1"
    )
    pins = {
        k if k.startswith("../") else "../c25/" + k: v
        for k, v in manifest["files"].items()
    }
    build = folder / "build_receipts/attempt01"
    receipt = json.loads((build / "build.json").read_text())
    assert receipt["exit_code"] == 0 and receipt["binary"] == digest(
        build / "stack_stage.so"
    )
    assert receipt["kernel"] == digest(folder / "fused.cuh") and receipt[
        "builder"
    ] == digest(folder / "fused.py")
    for f in [*build.rglob("*"), folder / "fused.cuh", *folder.glob("*.py")]:
        if f.is_file():
            pins[str(f.relative_to(folder))] = digest(f)
    cells: list[dict[str, Any]] = []
    for i, old in enumerate(manifest["cells"]):
        size = old["arguments"][old["arguments"].index("--tokens") + 1]
        fused = copy.deepcopy(old)
        fused.update(id="fused_" + size, script="fused.py")
        fused["arguments"][5] = digest(build / "build.json")
        tiled = copy.deepcopy(old)
        tiled.update(id="tiled_" + size, script="../c25/tiled.py")
        for j in (1, 3):
            tiled["arguments"][j] = "../c25/" + tiled["arguments"][j]
        if i == 0:
            cells.append(
                dict(
                    id="observe_128",
                    script="fused.py",
                    arguments=["observe", *fused["arguments"]],
                )
            )
        for cell in (tiled, fused) if i == 1 else (fused, tiled):
            cell["requires"] = [cells[-1]["id"]]
            cells.append(cell)
    return dict(
        files=pins,
        cells=cells,
        output="export_attempt01",
        max_seconds=1800,
        cell_timeout_seconds=230,
        minimum_headroom_bytes=1 << 30,
    )


def controller(source: str) -> str:
    """Require the observation panel before allowing the first paired timing."""
    anchor = 'data.get("numerical_gate_passed", False)'
    assert source.count(anchor) == 1
    return source.replace(
        anchor,
        """(
                    data.get("diagnostic_controls_passed") is True
                    and len(data.get("correctness", [])) == 12
                    and sum(len(c["panels"]) for c in data["correctness"]) == 36
                    and all(x["first_nonbitwise"] is None
                            for c in data["correctness"] for x in c["panels"])
                    if name == "observe_128" else data.get("numerical_gate_passed", False)
                )""",
    ).replace(
        'completed = sum(row["status"] == "completed" for row in results)',
        "completed = sum(eligibility.values())",
    )
