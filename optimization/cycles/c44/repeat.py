"""Check original runner and installed package against independent source locks."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from typing import Any

CYCLES = Path(__file__).resolve().parents[1]
SOURCE = CYCLES.parent / "native_port/denoiser_sources/attempt01"
RUNTIME = CYCLES.parent / "dell_xps/nucleo_cache_20261220"
TREE = "ab691c32f0b8f018f28ee4b2e1283781e499823f3f41e1895bb860ab650be20a"
MODEL = "d5cbc2ba526e81024878e2a920ae8f55335490bf307a3121d048f607232de1b9"


def verify_files(files: dict[str, str]) -> None:
    base = RUNTIME / "nucleo"
    actual = {
        str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in base.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    if files != actual:
        raise RuntimeError("Installed package changed")


def identity(bundle: Any, runner: Any, files: dict[str, str]) -> dict[str, Any]:
    # C20's environment() independently verified the untouched baseline.
    # Retain all runner, function, class, eval, hook and full tree checks.
    verify_files(files)
    assert (
        Path(inspect.getfile(type(runner))).resolve()
        == SOURCE / "runner/predict_rna.py"
    )
    assert bundle.digest(SOURCE / "nucleo/model/nucleo.py") == bundle.MODEL_SHA
    code = inspect.getsource(bundle.runner_identity)
    site = 'root = source_paths["runner"].parent.parent'
    assert code.count(site) == 1
    scope = dict(vars(bundle), SOURCE_TREE_SHA=TREE, MODEL_SHA=MODEL, RUNTIME=RUNTIME)
    exec(compile(code.replace(site, "root = RUNTIME"), bundle.__file__, "exec"), scope)
    result: dict[str, Any] = scope["runner_identity"](runner)
    return result


def main() -> int:
    path = CYCLES / "c43/repeat.py"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "c1cad7a198456b0a216cf95c6e52c81ff6b820fb5457b62b36f7e310587fe836"
    )
    spec = importlib.util.spec_from_file_location("package_controls", path)
    assert spec and spec.loader
    control: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(control)

    def existing() -> dict[str, str]:
        receipt = path.parent / "export_attempt01/n128/result.json"
        files: dict[str, str] = json.loads(receipt.read_text())["runtime_files"]
        verify_files(files)
        for name, candidate in control.FILES.items():
            assert files[name] == control.digest(CYCLES / "c42" / candidate)
        sys.path.insert(0, str(RUNTIME))
        module = importlib.import_module("nucleo")
        assert (
            module.__file__ and Path(module.__file__) == RUNTIME / "nucleo/__init__.py"
        )
        return files

    prior = control.program

    def program(source: str) -> str:
        raw: str = prior(source)
        site = "bundle.runner_identity(runner)"
        assert raw.count(site) == 2
        return raw.replace(
            site, "replay.installed_identity(bundle,runner,runtime_files)"
        )

    control.install = existing
    control.program = program
    sys.path.insert(0, str(CYCLES / "c20"))
    replay: Any = importlib.import_module("compare_transfer")
    replay.installed_identity = identity
    return int(control.main())


if __name__ == "__main__":
    raise SystemExit(main())
