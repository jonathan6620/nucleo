"""Lock the C34 replay plus a separate diagnostic binary and hooks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PARENT = "77ce6b2191ed43879668c3422be449c5946fb78a765e434dd0af447462110072"
BUILD = "2f26dbe6eb31123a82f9bbf28e271db7b9afc558e97c27614da3d4ecdd0244ec"
DIR = "build_receipts/attempt01/"
PANEL = "c4e5dfe7ab1066bdb5b573314b57bfe93e4895e253c0d4e7efca4b6d4d5d939e"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def controller(source: str) -> str:
    assert (
        hashlib.sha256(source.encode()).hexdigest()
        == "8c7e289fc5a75206fd008c2c1aa308b74ff31bb38e1e8ba494f010d164348e43"
    )
    return (
        source.replace(
            "667f304969d23b2211e62584543ea5188984056b5b9401f38dcb3549972fc635", BUILD
        )
        .replace(
            "b6beb85ab395a8e4747433002c119cf6fb5dda1b205fdf4ca6e76f1d4d2782cf",
            sha(ROOT / "compare.py"),
        )
        .replace(
            '(20 if data["status"] == "completed" else 10),',
            """17
            and data["debug"]["c34_replay"] and data["debug"]["restored"]
            and len(data["debug"]["fp32_panels"])==4
            and len(data["debug"]["substitutions"])==9
            and all(all(row["observation"].values()) for row in data["debug"]["precision"].values()),""",
        )
    )


def dispatch(source: str) -> str:
    assert source.count("cycles/c34/") == 2 and ROOT.name == "c37"
    return source.replace("cycles/c34/", "cycles/c37/")


def prepare(folder: Path) -> dict[str, Any]:
    path = folder.parent / "c34/manifest.json"
    assert sha(path) == PARENT
    data: dict[str, Any] = json.loads(path.read_text())
    files = {
        name if name.startswith("../") else "../c34/" + name: pin
        for name, pin in data["files"].items()
    }
    files["../c34/export_attempt01/n128_denoiser/original_panel_outputs.pt"] = PANEL
    for source in (*folder.glob("*.py"), folder / "probe.cuh"):
        files[source.name] = sha(source)
    receipt = folder / DIR / "build.json"
    assert sha(receipt) == BUILD
    files[DIR + "build.json"] = BUILD
    build = json.loads(receipt.read_text())
    for name, pin in build["staged_files"].items():
        assert sha(receipt.parent / name) == pin
        files[DIR + name] = pin
    assert files["build.py"] == files[DIR + "build_probes.py"]
    assert files["probe.cuh"] == files[DIR + "native_source/af3/src/probe37.cuh"]
    data["files"] = files
    (cell,) = data["cells"]
    args = cell["arguments"]
    for option, new in (
        ("--library", DIR + "denoiser.so"),
        ("--build-receipt", DIR + "build.json"),
        ("--build-sha256", BUILD),
    ):
        args[args.index(option) + 1] = new
    return data
