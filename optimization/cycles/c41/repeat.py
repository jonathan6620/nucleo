"""Full C28 controls with unchanged transfer policy and the fork sampler cache."""

from __future__ import annotations
import ast
import hashlib
import importlib
import inspect
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager, ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
CYCLES = ROOT.parent
START = {
    "nucleo.model.nucleo": (
        "7d4e1bfc4c16337e95366a1e8a6d70238aa1a78a7a8224fe78ebf7711702af7d",
        "candidate_model.py",
        {"Nucleo": {"sample_diffusion"}},
    ),
    "nucleo.model.modules.transformer": (
        "32adb0c09b5fdb06654ea451eecff26761900acbe5a7f2cde038d56e35ba8eb0",
        "candidate_transformer.py",
        {
            "AttentionPairBias": {
                "local_multihead_attention",
                "standard_multihead_attention",
            },
            "AtomAttentionEncoder": {"forward", "_aggregate"},
        },
    ),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def install(row: dict[str, Any], enabled: bool = True) -> Iterator[None]:
    """Only replace the changed class methods for this arm, on the same weights."""
    cache = importlib.import_module("dell_cache")
    observations: list[dict[str, Any]] = []
    row["cache"] = observations

    @contextmanager
    def observe(inputs: dict[str, Any], *, enabled: bool) -> Iterator[None]:
        with cache.sampling_cache(inputs, enabled=enabled):
            state = cache.active_cache.get()
            yield
            values = (
                []
                if state is None
                else [
                    t
                    for entry in state.values()
                    for t in (entry if isinstance(entry, tuple) else (entry,))
                ]
            )
            observations.append(
                dict(
                    entries=len(state or {}),
                    bytes=sum(t.nbytes for t in values),
                    pair=list(inputs["pair_z"].shape),
                    enabled=bool(enabled),
                )
            )

    with ExitStack() as stack:
        stack.enter_context(
            patch.dict(os.environ, NUCLEO_DELL_CACHE="1" if enabled else "0")
        )
        for name, (pin, file, classes) in START.items():
            module = importlib.import_module(name)
            assert module.__file__ and digest(Path(module.__file__)) == pin
            source = ROOT / file
            scope = dict(
                vars(module), sampling_cache=observe, active_cache=cache.active_cache
            )
            tree = ast.parse(source.read_text())
            for cls, methods in classes.items():
                owner = getattr(module, cls)
                (node,) = [
                    n
                    for n in tree.body
                    if isinstance(n, ast.ClassDef) and n.name == cls
                ]
                for method in methods:
                    (fn,) = [
                        n
                        for n in node.body
                        if isinstance(n, ast.FunctionDef) and n.name == method
                    ]
                    exec(
                        compile(
                            ast.Module(body=[fn], type_ignores=[]), str(source), "exec"
                        ),
                        scope,
                    )
                    stack.enter_context(
                        patch.object(
                            owner, method, scope[method], create=method == "_aggregate"
                        )
                    )
        yield
    assert cache.active_cache.get() is None
    if len(observations) != 1 or observations[0]["entries"] != (31 if enabled else 0):
        raise RuntimeError(f"Unexpected sampler cache use {observations}")


def predict(runner: Any, working: Any, arm: str, row: dict[str, Any]) -> Any:
    if arm == "original":
        return runner.predict(working)
    with install(row):
        return runner.predict(working)


def program(source: str) -> str:
    start = source.index("                transfer = (")
    end = source.index("                if transfer is not None:", start)
    source = source[:start] + "                transfer = None\n" + source[end:]
    assert source.count("prediction = runner.predict(working)") == 1
    return source.replace("cpu_bond_mask", "dell_cache").replace(
        "prediction = runner.predict(working)",
        "prediction = predict(runner,working,arm,row)",
    )


def main() -> int:
    sys.path.insert(0, str(CYCLES / "c20"))
    replay: Any = importlib.import_module("compare_transfer")
    assert (
        digest(Path(replay.__file__))
        == "4f5651afa5eade3db76d959508d5d981bd75f866c619a4b147c4b8d14265c251"
    )
    namespace = dict(vars(replay), predict=predict)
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
    worker = control.read_text().replace(
        "N128 bond-mask residency", "N128 sampler cache, unmodified transfer policy"
    )
    scope: dict[str, Any] = dict(__file__=str(control), __name__="c28_controls")
    exec(compile(worker, str(control), "exec"), scope)
    return int(scope["main"]())


if __name__ == "__main__":
    raise SystemExit(main())
