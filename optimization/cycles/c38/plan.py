"""Use unmodified C34 inputs, binary and controls after a matched precision change."""

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PARENT = "77ce6b2191ed43879668c3422be449c5946fb78a765e434dd0af447462110072"
PANEL = "c4e5dfe7ab1066bdb5b573314b57bfe93e4895e253c0d4e7efca4b6d4d5d939e"
PROBE = "f483e7027b643a6ff70a96b3220a23c47b768a3e28852d72e60046a5e5826fd8"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def controller(source: str) -> str:
    assert (
        hashlib.sha256(source.encode()).hexdigest()
        == "8c7e289fc5a75206fd008c2c1aa308b74ff31bb38e1e8ba494f010d164348e43"
    )
    return source.replace(
        "b6beb85ab395a8e4747433002c119cf6fb5dda1b205fdf4ca6e76f1d4d2782cf",
        sha(ROOT / "compare.py"),
    ).replace(
        '(20 if data["status"] == "completed" else 10),',
        """(30 if data["status"] == "completed" else 20)
            and data["precision_test"]["restored_replay"]
            and len(data["precision_test"]["comparisons"]) == 4
            and all(row["isolated_matches_full"] and row["cached_matches_full"] and row["convolutions"] == 24
                    for row in data["precision_test"]["comparisons"].values()),""",
    )


def dispatch(source: str) -> str:
    assert source.count("cycles/c34/") == 2 and ROOT.name == "c38"
    return source.replace("cycles/c34/", "cycles/c38/")


def prepare(folder: Path) -> dict[str, Any]:
    path = folder.parent / "c34/manifest.json"
    assert sha(path) == PARENT
    data: dict[str, Any] = json.loads(path.read_text())
    files = {
        name if name.startswith("../") else "../c34/" + name: pin
        for name, pin in data["files"].items()
    }
    files["../c34/export_attempt01/n128_denoiser/original_panel_outputs.pt"] = PANEL
    files["../c37/export_attempt01/n128_denoiser/result.json"] = PROBE
    for source in folder.glob("*.py"):
        files[source.name] = sha(source)
    data["files"] = files
    return data
