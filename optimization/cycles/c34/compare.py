"""C19 three-way denoiser comparison with C26's scoped reduction control."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any


def main() -> int:
    original: Any = importlib.import_module("compare_denoiser_v2")
    compare = original.compare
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

        original.environment = setup
        try:
            compare(args, report)
            # Two observation calls plus two original arms per panel.
            # A passing comparison also has 3 warmups, 1 trace and 6 timings.
            expected = 20 if report["status"] == "completed" else 10
            original.require(
                len(calls) == expected, "Unexpected atom aggregation count"
            )
        finally:
            original.environment = environment
            if utils is not None:
                utils.scatter = scatter

    original.compare = diagnostic
    try:
        return int(original.main())
    finally:
        original.compare = compare


if __name__ == "__main__":
    raise SystemExit(main())
