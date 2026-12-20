"""Replay C24 with deterministic reductions only inside atom-to-token scatter."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c24"))
    replay: Any = importlib.import_module("repeat")
    run = replay.run
    environment = replay.original.environment

    def diagnostic(args: Any, report: dict[str, Any]) -> None:
        calls: list[list[int]] = []
        report.update(schema="deterministic_atom_scatter_v1", scatter_shapes=calls)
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

        replay.original.environment = setup
        try:
            run(args, report)
            if not calls or len(calls) != len(report["calls"]):
                raise RuntimeError("Expected one atom aggregation per denoiser call")
        finally:
            replay.original.environment = environment
            if utils is not None:
                utils.scatter = scatter

    replay.run = diagnostic
    return int(replay.main())


if __name__ == "__main__":
    raise SystemExit(main())
