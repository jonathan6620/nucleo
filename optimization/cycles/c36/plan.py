"""Use the C33 view cells with direct attention output."""

import hashlib
import json
from pathlib import Path
from typing import Any


def dispatch(source: str, cycle: str) -> str:
    assert cycle == "c36" and source.count("/cycles/c33") == 1
    return source.replace("/cycles/c33", "/cycles/" + cycle)


def prepare(folder: Path) -> dict[str, Any]:
    path = folder.parent / "c33/manifest.json"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "11e7f97649cceadcd06b0d2e02de9fe87ca51a85ce34b7355a1e12d844ec2222"
    )
    data: dict[str, Any] = json.loads(path.read_text())
    assert (
        hashlib.sha256((folder / "cycle_driver.py").read_bytes()).hexdigest()
        == data["files"]["cycle_driver.py"]
    )
    for source in folder.glob("*.py"):
        data["files"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    data["cells"] = [
        dict(
            id=cell["id"].replace("_view", "_direct"),
            script="attention.py",
            arguments=cell["arguments"],
        )
        for cell in data["cells"]
        if cell["id"].endswith("_view")
    ]
    assert len(data["cells"]) == 2
    return data
