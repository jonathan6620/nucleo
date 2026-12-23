"""Check historical optimized PyTorch runs against the freshly captured release.

This script reads only. Run from the old validated Dell comparison directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(results: Path, current: Path, seed: int) -> dict[str, Any]:
    tag = "paired_v1_x5_r0_torch" if seed == 404 else f"more_v1_x5_s{seed}_torch"
    directory = results / tag
    meta = json.loads((directory / "process.json").read_bytes())
    if digest(directory / "result.json") != meta["result_sha256"]:
        raise ValueError(tag)
    original = json.loads((current / str(seed) / "result.json").read_bytes())
    candidate = json.loads((directory / "result.json").read_bytes())
    if (
        candidate.get("seed", 404) != seed
        or candidate["samples"] != 5
        or candidate["guard"]["failure"]
        or meta["free_mib"] < 1024
    ):
        raise ValueError(f"Earlier process failed verification in {tag}")
    if (
        original["status"] != "passed"
        or original["seed"] != seed
        or original["dtype"] != "bf16"
        or original["samples"] != 5
    ):
        raise ValueError(f"Unexpected reference run for {tag}")
    if set(original["cases"]) != set(candidate["files"]):
        raise ValueError("Different jobs")
    pairs = matches = 0
    for target, files in candidate["files"].items():
        for key, expected in files.items():
            suffix = (
                Path(target)
                / f"seed_{seed}"
                / "predictions"
                / f"{target}_seed_{seed}_{key}"
            )
            new = original["cases"][target]["files"][key]
            if (
                digest(directory / "output" / suffix) != expected
                or digest(current / "output" / suffix) != new
            ):
                raise ValueError(f"Changed file for {tag} {target} {key}")
            if key.endswith(".cif"):
                pairs += 1
                matches += int(expected == new)
    if pairs != 15:
        raise ValueError("Expected 15 structures per run")
    return dict(
        tag=tag,
        seed=seed,
        wall_s=meta["wall_s"],
        free_mib=meta["free_mib"],
        original_run=meta["result_sha256"],
        probe=candidate["probe"],
        structures=pairs,
        identical_cifs=matches,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("current", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = [check(args.results, args.current, seed) for seed in range(404, 409)]
    report = dict(
        median_wall_s=statistics.median(r["wall_s"] for r in rows),
        structures=sum(r["structures"] for r in rows),
        identical_cifs=sum(r["identical_cifs"] for r in rows),
    )
    print(report)
    with args.output.open("x") as stream:
        json.dump(dict(summary=report, rows=rows), stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
