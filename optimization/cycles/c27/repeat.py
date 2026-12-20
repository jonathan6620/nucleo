"""Apply the C26 reduction control to all three C23 predictions."""

import importlib
import sys
from pathlib import Path
from typing import Any


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c23"))
    replay: Any = importlib.import_module("repeat")
    run, load = replay.run, replay.load

    def diagnostic(args: Any, report: dict[str, Any]) -> None:
        utils: Any = None
        scatter: Any = None
        counts: dict[str, int] = {}
        report.update(
            schema="deterministic_prediction_repeat_v1", scatter_counts=counts
        )

        def load_helper(*values: Any) -> Any:
            helper = load(*values)
            environment = helper.environment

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
                    shape = str(list(kwargs["src"].shape))
                    counts[shape] = counts.get(shape, 0) + 1
                    enabled = torch.are_deterministic_algorithms_enabled()
                    warn = torch.is_deterministic_algorithms_warn_only_enabled()
                    try:
                        torch.use_deterministic_algorithms(True)
                        return scatter(**kwargs)
                    finally:
                        torch.use_deterministic_algorithms(enabled, warn_only=warn)

                utils.scatter = controlled
                return torch, bundle, support

            helper.environment = setup
            return helper

        replay.load = load_helper
        try:
            run(args, report)
            if counts.get("[1, 2745, 768]", 0) < 600:
                raise RuntimeError("Incomplete denoiser scatter coverage")
        finally:
            replay.load = load
            if utils is not None:
                utils.scatter = scatter

    replay.run = diagnostic
    return int(replay.main())


if __name__ == "__main__":
    raise SystemExit(main())
