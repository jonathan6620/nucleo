"""Reproduce C34 and diagnose its failed gate, with no timing branch."""

from __future__ import annotations

import importlib
import sys
import inspect
from pathlib import Path
from typing import Any


def main() -> int:
    original: Any = importlib.import_module("compare_denoiser_v2")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    probe: Any = importlib.import_module("inspect_run")
    original_compare = original.compare
    source = inspect.getsource(original_compare)
    anchor = "            if not numerical_pass:"
    assert source.count(anchor) == 1
    source = (
        source[: source.index(anchor)]
        + """            require(not numerical_pass, "Expected C34 numerical failure")
            report["status"] = "numerical_failure"
            report["timings"] = []
            investigate(locals(),original)
"""
        + source[source.index('    finally:\n        report["device_guard"]') :]
    )
    namespace = dict(vars(original), investigate=probe.investigate, original=original)
    exec(compile(source, original.__file__, "exec"), namespace)
    compare = namespace["compare"]
    environment = original.environment

    def diagnostic(args: Any, report: dict[str, Any]) -> None:
        calls: list[list[int]] = []
        report.update(
            scatter_shapes=calls,
            policy="deterministic_atom_to_token",
            wrapper_sha256=original.digest(Path(__file__)),
        )
        utils: Any = None
        scatter: Any = None

        def setup(source: Path) -> Any:
            nonlocal utils, scatter
            torch, bundle, support = environment(source)
            utils = importlib.import_module("nucleo.model.utils")
            scatter = utils.scatter

            def controlled(**kwargs: Any) -> Any:
                if (
                    sys._getframe(1).f_code
                    is not utils.aggregate_atom_to_token.__code__
                ):
                    return scatter(**kwargs)
                calls.append(list(kwargs["src"].shape))
                enabled = torch.are_deterministic_algorithms_enabled()
                warn = torch.is_deterministic_algorithms_warn_only_enabled()
                try:
                    torch.use_deterministic_algorithms(True)
                    return scatter(**kwargs)
                finally:
                    torch.use_deterministic_algorithms(enabled, warn_only=warn)

            utils.scatter = controlled
            return torch, bundle, support

        namespace["environment"] = setup
        try:
            compare(args, report)
            # C34's ten original calls, two observed/plain pairs,
            # then three further uncached FP32 change and reset calls.
            expected = 17
            original.require(
                len(calls) == expected, "Unexpected atom aggregation count"
            )
        finally:
            namespace["environment"] = environment
            if utils is not None:
                utils.scatter = scatter

    original.compare = diagnostic
    try:
        return int(original.main())
    finally:
        original.compare = original_compare


if __name__ == "__main__":
    raise SystemExit(main())
