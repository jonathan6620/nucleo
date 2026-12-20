"""C20 parity protocol with deterministic atom aggregation in both arms."""

import importlib
import sys
from pathlib import Path
from typing import Any


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c20"))
    replay: Any = importlib.import_module("compare_transfer")
    run = replay.run

    def diagnostic(args: Any, report: dict[str, Any]) -> None:
        # Both arms run in one fresh process using C20's verified source tree.
        torch = importlib.import_module("torch")
        sys.path.insert(0, str(args.source.resolve()))
        utils: Any = importlib.import_module("nucleo.model.utils")
        scatter = utils.scatter
        counts: dict[str, int] = {}
        report.update(scatter_counts=counts, deterministic_atom_aggregation=True)
        report["scope"] = (
            "N128 bond-mask residency with deterministic atom aggregation in both arms"
        )

        def controlled(**kwargs: Any) -> Any:
            if sys._getframe(1).f_code is not utils.aggregate_atom_to_token.__code__:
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
        try:
            run(args, report)
            if counts.get("[1, 2745, 768]") != 1200:
                raise RuntimeError("Incomplete denoiser scatter coverage")
        finally:
            utils.scatter = scatter

    replay.run = diagnostic
    return int(replay.main())


if __name__ == "__main__":
    raise SystemExit(main())
