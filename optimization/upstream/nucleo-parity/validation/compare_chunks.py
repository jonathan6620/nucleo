"""Check the smaller reference memory settings against the default on R2429."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT / "casp17"))
from candidate import Prediction  # noqa: E402
from evaluate import compare_original, oracle_draws  # noqa: E402
from panel import (  # noqa: E402
    CHECKPOINT,
    N,
    PANELS,
    RELEASE,
    SEED,
    load_panel,
    require,
    sha,
    write,
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--default", type=Path, required=True)
    p.add_argument("--reduced", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.repo.resolve() / "benchmark"))
    from scoring import tools

    targets = PANELS["r2429"]
    (target,) = targets
    load_panel(args.repo, targets)
    expected = sha(args.repo / "casp17" / target / "inputs" / "bare_input.json")
    captures = []
    draws = []
    versions = set()
    for folder, rows, limit in [(args.default, None, None), (args.reduced, 64, 4432)]:
        cache = folder / "result.json"
        data = json.loads(cache.read_bytes())
        require(
            data["sources"] == {target: expected}
            and data.get("chunk_size") == rows
            and data.get("allocator_mib") == limit,
            "Unexpected input or reference memory settings",
        )
        draws.append(oracle_draws(folder, targets)[target])
        versions.add(data["torch"])
        captures.append(
            dict(
                receipt_sha256=sha(cache),
                helper_sha256=data["probe"],
                chunk_override=rows,
                allocator_mib=limit,
                min_free_mib=data["guard"]["minimum_observed_free_bytes"] // 2**20,
            )
        )
    require(len(versions) == 1, "Different Torch builds")
    candidates = [
        Prediction(x.path, x.rank, i, x.confidence) for i, x in enumerate(draws[1])
    ]
    result = dict(
        release=RELEASE,
        checkpoint_sha256=CHECKPOINT,
        torch=versions.pop(),
        target=target,
        seed=SEED,
        samples=N,
        usalign=tools.assert_usalign(),
        captures=captures,
    )
    comparison = compare_original(target, candidates, draws[0])
    write(args.out, dict(**result, **comparison))
    print(comparison["summary"])
    return 0 if comparison["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
