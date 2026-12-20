"""Import the integrated Dell code normally and replay the locked C42 controls."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import os
from pathlib import Path
import shutil
import sys
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
CYCLES = ROOT.parent
STUDY = CYCLES.parent
RUNTIME = STUDY / "dell_xps/nucleo_cache_20261220"
FILES = {
    "model/dell_cache.py": "dell_cache.py",
    "model/nucleo.py": "candidate_model.py",
    "model/modules/transformer.py": "candidate_transformer.py",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install() -> dict[str, str]:
    base = STUDY / "native_port/denoiser_sources/attempt01/nucleo"
    RUNTIME.mkdir(exist_ok=False)
    files = {}
    sources = {
        str(p.relative_to(base)): p
        for p in base.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    sources.update({k: CYCLES / "c42" / v for k, v in FILES.items()})
    for relative, source in sorted(sources.items()):
        target = RUNTIME / "nucleo" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        files[relative] = digest(target)
        assert files[relative] == digest(source)
    sys.path.insert(0, str(RUNTIME))
    module = importlib.import_module("nucleo")
    assert module.__file__ and Path(module.__file__) == RUNTIME / "nucleo/__init__.py"
    return files


def observe(shape: str, sizes: list[int]) -> None:
    if shape == "[1, 2745, 768]":
        cache = importlib.import_module("nucleo.model.dell_cache").active_cache.get()
        sizes.append(len(cache or {}))


def validate(scope: dict[str, Any], replay: Any, sizes: list[int]) -> None:
    row, torch, np, arm, report = (
        scope[k] for k in ("row", "torch", "np", "arm", "report")
    )
    cache = importlib.import_module("nucleo.model.dell_cache")
    for relative in FILES:
        module = "nucleo." + relative.removesuffix(".py").replace("/", ".")
        assert Path(sys.modules[module].__file__ or "") == RUNTIME / "nucleo" / relative
    assert cache.active_cache.get() is None
    assert sizes == ([4] + [31] * 199 if arm == "dell_cache" else [0] * 200), sizes[:3]
    row["arms"][arm]["cache_entries"] = [sizes[0], sizes[-1]]
    sizes.clear()
    # The manifest pins locally generated prediction/RNG tuples, including NumPy arrays.
    path = CYCLES / "c42/export_attempt01/n128" / (row["panel"] + "_original.pt")
    prior = torch.load(path, map_location="cpu", weights_only=False)
    replay.require(
        replay.same_tree(scope["cpu_output"], prior["prediction"], torch, np),
        "C42 output changed",
    )
    replay.require(
        replay.same_tree(scope["final_rng"], prior["final_rng"], torch, np),
        "C42 random state changed",
    )
    row["arms"][arm]["c42_match"] = True
    report["runtime"] = str(RUNTIME)


def program(source: str) -> str:
    start = source.index("                transfer = (")
    end = source.index("                if transfer is not None:", start)
    source = source[:start] + "                transfer = None\n" + source[end:]
    return (
        source.replace("cpu_bond_mask", "dell_cache")
        .replace(
            'for arm in ("original", "dell_cache"):',
            'for arm in ("dell_cache","original"):',
        )
        .replace(
            "                    prediction = runner.predict(working)",
            """                    with switch.dict(os.environ,NUCLEO_DELL_CACHE="1" if arm=="dell_cache" else "0"):
                        prediction = runner.predict(working)""",
        )
        .replace(
            "                    del prediction",
            "                    validate(locals(),replay,sizes)\n                    del prediction",
        )
        .replace(
            '    report["panels"] = []',
            '    report["panels"] = []\n    report["runtime_files"] = runtime_files',
        )
    )


def main() -> int:
    runtime_files = install()
    sizes: list[int] = []
    sys.path.insert(0, str(CYCLES / "c20"))
    replay: Any = importlib.import_module("compare_transfer")
    assert (
        digest(Path(replay.__file__))
        == "4f5651afa5eade3db76d959508d5d981bd75f866c619a4b147c4b8d14265c251"
    )
    namespace = dict(
        vars(replay),
        switch=patch,
        os=os,
        validate=validate,
        sizes=sizes,
        replay=replay,
        runtime_files=runtime_files,
    )
    exec(
        compile(program(inspect.getsource(replay.run)), replay.__file__, "exec"),
        namespace,
    )
    replay.run = namespace["run"]
    control = CYCLES / "c28/repeat.py"
    assert (
        digest(control)
        == "3f3b2839be48bdf69ed5d5e6817633edf02020f47506577c1b5f52aff0525c9e"
    )
    worker = (
        control.read_text()
        .replace("N128 bond-mask residency", "N128 installed sampler cache on/off")
        .replace(
            "            enabled = torch.are_deterministic",
            "            observe(shape,sizes)\n            enabled = torch.are_deterministic",
        )
    )
    scope: dict[str, Any] = dict(
        __file__=str(control), __name__="c28_controls", observe=observe, sizes=sizes
    )
    exec(compile(worker, str(control), "exec"), scope)
    return int(scope["main"]())


if __name__ == "__main__":
    raise SystemExit(main())
