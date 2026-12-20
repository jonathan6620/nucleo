"""Rebase the full-prediction test on a pinned copy of the fork changes."""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PARENT = "4508b910b997bead324fbf4d8f3f05676da4e68e16a3ee0032c1121173089cf0"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(source: Path) -> None:
    for name, dest in (
        ("dell_cache.py", "dell_cache.py"),
        ("nucleo.py", "candidate_model.py"),
        ("modules/transformer.py", "candidate_transformer.py"),
    ):
        path = source / "nucleo/model" / name
        assert not (ROOT / dest).exists()
        shutil.copyfile(path, ROOT / dest)


def controller(source: str) -> str:
    assert (
        hashlib.sha256(source.encode()).hexdigest()
        == "02f01a54db79a1c0fd4d405801cb46815486063ff6069bfe8c9b869b899ae666"
    )
    return source.replace(
        "success(data, code)",
        """success({**data,"panels":[{**r,"arms":{"original":r["arms"]["original"],"cpu_bond_mask":r["arms"]["dell_cache"]}} for r in data["panels"]]}, code)
            and all(set(r["arms"])=={"original","dell_cache"} and r["cache"][0]["entries"]==31 for r in data["panels"])
            and data["device_guard"]["failure"] is None""",
    )


def dispatch(source: str) -> str:
    assert source.count("cycles/c28/") == 2 and ROOT.name == "c41"
    return source.replace("cycles/c28/", "cycles/c41/")


def prepare(folder: Path) -> dict[str, Any]:
    parent = folder.parent / "c28/manifest.json"
    assert sha(parent) == PARENT
    data: dict[str, Any] = json.loads(parent.read_text())
    files = {
        name if name.startswith("../") else "../c28/" + name: pin
        for name, pin in data["files"].items()
    }
    files.update({p.name: sha(p) for p in folder.glob("*.py")})
    data["files"] = files
    return data
