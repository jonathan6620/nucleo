"""Rebase the full-prediction test on a pinned copy of the fork changes."""

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PARENT = "4508b910b997bead324fbf4d8f3f05676da4e68e16a3ee0032c1121173089cf0"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def controller(source: str) -> str:
    assert (
        hashlib.sha256(source.encode()).hexdigest()
        == "02f01a54db79a1c0fd4d405801cb46815486063ff6069bfe8c9b869b899ae666"
    )
    return source.replace(
        "success(data, code)",
        """code == 0 and success({**data,"panels":[{**r,"arms":{"original":r["arms"]["original"],"cpu_bond_mask":r["arms"]["dell_cache"]}} for r in data["panels"]]}, code)
            and all(set(r["arms"])=={"original","dell_cache"} and r["arms"]["dell_cache"]["cache_entries"]==[4,31] and r["arms"]["original"]["cache_entries"]==[0,0] and all(a["c42_match"] for a in r["arms"].values()) for r in data["panels"])
            and data["device_guard"]["failure"] is None""",
    )


def dispatch(source: str) -> str:
    assert source.count("cycles/c28/") == 2 and ROOT.name == "c44"
    return source.replace("cycles/c28/", "cycles/c44/")


def prepare(folder: Path) -> dict[str, Any]:
    parent = folder.parent / "c28/manifest.json"
    assert sha(parent) == PARENT
    data: dict[str, Any] = json.loads(parent.read_text())
    files = {
        name if name.startswith("../") else "../c28/" + name: pin
        for name, pin in data["files"].items()
    }
    prior = folder.parent / "c42"
    assert (
        sha(prior / "manifest.json")
        == "e8682e455fa32920cd9a6a68aec0214b4d5ebc7abab3663410e47f5a81ca52e3"
    )
    pins = json.loads((prior / "manifest.json").read_text())["files"]
    for name in ("dell_cache.py", "candidate_model.py", "candidate_transformer.py"):
        files["../c42/" + name] = pins[name]
    result = prior / "export_attempt01/n128/result.json"
    data42 = json.loads(result.read_text())
    assert (
        len(data42["timings"]) == 8
        and data42["status"] == "complete_prediction_bitwise_parity_passed"
    )
    for row in data42["panels"]:
        name = "export_attempt01/n128/" + row["panel"] + "_original.pt"
        assert sha(prior / name) == row["arms"]["original"]["sha256"]
        files["../c42/" + name] = sha(prior / name)
    files["../c43/repeat.py"] = (
        "c1cad7a198456b0a216cf95c6e52c81ff6b820fb5457b62b36f7e310587fe836"
    )
    files["../c43/export_attempt01/n128/result.json"] = (
        "3a0c511edac7e789f207f4ccead991a15ef78232fb213d8f2588a1791d1c3f2d"
    )
    files.update({p.name: sha(p) for p in folder.glob("*.py")})
    data["files"] = files
    return data
