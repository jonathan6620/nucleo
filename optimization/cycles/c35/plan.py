"""Compare direct transition residuals with one or eight chunks per block."""

import hashlib
import json
from pathlib import Path
from typing import Any


def dispatch(source: str, cycle: str) -> str:
    assert cycle == "c35" and source.count("/cycles/c33") == 1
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
            id=cell["id"].replace("_view", f"_chunks{chunks}"),
            script="transition.py",
            arguments=[*cell["arguments"], "--chunks", str(chunks)],
        )
        for cell in data["cells"]
        if cell["id"].endswith("_view")
        for chunks in (8, 1)
    ]
    assert len(data["cells"]) == 4
    return data
