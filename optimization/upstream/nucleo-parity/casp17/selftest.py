"""Positive control for the public CASP17 comparison. No weights or GPU."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from candidate import Prediction  # noqa: E402
from evaluate import compare_submissions  # noqa: E402
from panel import N, PANELS, load_panel, require  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=tuple(PANELS), default="quick")
    parser.add_argument("--repo", required=True, type=Path)
    args = parser.parse_args()
    root = args.repo.resolve()
    sys.path.insert(0, str(root / "benchmark"))
    from scoring import tools

    tools.assert_usalign()
    _, arms = load_panel(root, PANELS[args.panel])
    for name, bundles in arms.items():
        for arm, files in bundles.items():
            predictions = [
                Prediction(f, rank, None, {}) for rank, f in enumerate(files)
            ]
            row = compare_submissions(name, predictions, {arm: files}, 4)[arm]
            require(
                row["rank_equivalent"]
                and row["rank_matched_tm"] == 1
                and row["one_to_one_tm"] == 1
                and row["one_to_one_worst_c1p"] == 0,
                f"Failed self-comparison for {name} {arm}",
            )
            print(name, arm, f"{N}/{N} identical structures", flush=True)
    require("torch" not in sys.modules, "Unexpected PyTorch import")


if __name__ == "__main__":
    main()
