"""Gate cached FP32 timings on C39 agreement and invalidation controls."""

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PARENT = "cdf9a13b91c106fcaef92f365c105d3e8e4266128564b7e8dfd7adc5daf1157e"
DIR = "build_receipts/attempt01/"
BUILD = "8112d2f55a7e49fea765eb3e828e47b88b12a80c066005a4a39227f7c3466d4f"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def controller(source: str) -> str:
    assert (
        hashlib.sha256(source.encode()).hexdigest()
        == "1571492dc2c6dd075996f6bf6460061a23b49e49de59f3eb023ffef45fff3769"
    )
    return (
        source.replace(
            "fb4f56e023eb10d7207af8a91e891689352968fae5e9cfe552da4aefd0bc7eb8",
            sha(ROOT / "compare.py"),
        )
        .replace(
            "667f304969d23b2211e62584543ea5188984056b5b9401f38dcb3549972fc635", BUILD
        )
        .replace(
            'native["preparation_calls"] == 2 * native["warm_calls"] + native["step_calls"]',
            'native["preparation_calls"] == native["bind_calls"] == 3 and all(data["cache_test"][k] is True for k in ("changed","restored","c39_match"))',
        )
        .replace(
            'expected_order = ["original_uncached", "native_uncached"]',
            'expected_order = ["original_captured_cache", "native_cached"]',
        )
    )


def dispatch(source: str) -> str:
    assert source.count("cycles/c39/") == 2 and ROOT.name == "c40"
    return source.replace("cycles/c39/", "cycles/c40/")


def prepare(folder: Path) -> dict[str, Any]:
    path = folder.parent / "c39/manifest.json"
    assert sha(path) == PARENT
    data: dict[str, Any] = json.loads(path.read_text())
    files = {
        name if name.startswith("../") else "../c39/" + name: pin
        for name, pin in data["files"].items()
    }
    panel = "../c39/export_attempt01/n128_denoiser/"
    files[panel + "result.json"] = (
        "99fc88ceadca557bf4bb333621012f7f81a1ebd1bd74e7cb9bc8d0e6608d1df9"
    )
    files[panel + "original_panel_outputs.pt"] = (
        "f8724361aa8f91115c4f34895fe0f2573f84c1cdee8609c8416bc615aa18c47d"
    )
    for source in folder.glob("*.py"):
        files[source.name] = sha(source)
    receipt = folder / DIR / "build.json"
    assert sha(receipt) == BUILD
    files[DIR + "build.json"] = BUILD
    build = json.loads(receipt.read_text())
    for name, pin in build["staged_files"].items():
        assert sha(receipt.parent / name) == pin
        files[DIR + name] = pin
    assert files["build.py"] == files[DIR + "build_cache.py"]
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
