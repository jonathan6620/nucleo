"""Relocate C32's unlaunched cells, keeping the same worker and inputs."""

import hashlib
import json
from pathlib import Path
from typing import Any


def dispatch(source: str, cycle: str) -> str:
    assert source.count("/cycles/c15") == 1 and cycle == "c33"
    updated = source.replace("/cycles/c15", "/cycles/" + cycle)
    return updated.replace(
        "    manifest = ",
        """    if Path(REMOTE).name != ROOT.name:
        raise RuntimeError("Remote directory mismatch")
    manifest = """,
    )


def prepare(folder: Path) -> dict[str, Any]:
    path = folder.parent / "c32/manifest.json"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "89757e111c0b1350454f1253a84b5ce07f707618a43c59b59a0b66e567d82fcb"
    )
    manifest: dict[str, Any] = json.loads(path.read_text())
    files = manifest["files"]
    assert (
        hashlib.sha256((folder / "cycle_driver.py").read_bytes()).hexdigest()
        == files["cycle_driver.py"]
    )
    files["../c32/compare_stack.py"] = files.pop("compare_stack.py")
    for source in folder.glob("*.py"):
        files[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    for cell in manifest["cells"]:
        cell["script"] = "../c32/compare_stack.py"
    return manifest
