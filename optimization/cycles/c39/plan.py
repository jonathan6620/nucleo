"""Keep C38's library, cache, precision controls, trace and timing gates."""

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PARENT = "2c39d468f7f33a7360ca1fa263b1669cc2836a737a09c60d729ba0df29b3d095"


def controller(source: str) -> str:
    assert (
        hashlib.sha256(source.encode()).hexdigest()
        == "95d18c5fe39c8ac57b04725eab5262be0e493789d0a31d46c03fe4f0548cc9ce"
    )
    return source.replace(
        "3fc4a943a324427a1927cf0e1461b908fec011ab6884bf6ed0a092d7938eaeb2",
        hashlib.sha256((ROOT / "compare.py").read_bytes()).hexdigest(),
    ).replace(
        'and data["precision_test"]["restored_replay"]',
        'and data["flat_checks"] == [True]*20 and data["precision_test"]["restored_replay"]',
    )


def dispatch(source: str) -> str:
    assert source.count("cycles/c38/") == 2 and ROOT.name == "c39"
    return source.replace("cycles/c38/", "cycles/c39/")


def prepare(folder: Path) -> dict[str, Any]:
    path = folder.parent / "c38/manifest.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PARENT
    data: dict[str, Any] = json.loads(path.read_text())
    files = {
        name if name.startswith("../") else "../c38/" + name: pin
        for name, pin in data["files"].items()
    }
    for source in folder.glob("*.py"):
        files[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    data["files"] = files
    return data
