"""Collect the different timing boundaries for the five 3-job runs on the Dell."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any


def summarize(
    native_dir: Path, release_dir: Path, log: Path, name: str
) -> dict[str, Any]:
    elapsed = {
        int(seed): float(seconds)
        for seed, seconds in re.findall(
            r"Seed (\d+) done\. Time: ([\d.]+)s\.", log.read_text()
        )
    }
    records = []
    for seed in range(404, 409):
        r = json.loads((release_dir / str(seed) / "result.json").read_bytes())
        if (
            r["status"] != "passed"
            or r["ordered"]
            or r["seed"] != seed
            or r["samples"] != 5
        ):
            raise ValueError(f"Unexpected release job {name} {seed}")
        if r["dtype"] != name or (name == "fp32" and r["cudnn_tf32"]):
            raise ValueError("Unexpected reference precision")
        native = json.loads((native_dir / f"full{seed}" / "receipt.json").read_bytes())
        names = [n for n, _ in native["jobs"]]
        if (
            names != ["9CFN", "9NAM", "9E75"]
            or set(names) != set(r["cases"])
            or "--f32" not in native["command"]
        ):
            raise ValueError("Unexpected native comparison")
        calls = {n: r["cases"][n]["prediction_s"] for n in names}
        if elapsed[seed] + 0.1 < sum(calls.values()):
            raise ValueError("Inconsistent durations")
        records.append(
            dict(
                seed=seed,
                native_process_s=native["wall_s"],
                original_seed_s=elapsed[seed],
                original_predict_s=calls,
                native_min_free_mib=native["guard"]["min_free_mib"],
                original_min_free_mib=r["guard"]["minimum_observed_free_bytes"]
                // (1024 * 1024),
            )
        )
    return dict(
        median_native_process_s=statistics.median(
            row["native_process_s"] for row in records
        ),
        median_original_seed_s=statistics.median(
            row["original_seed_s"] for row in records
        ),
        median_original_predict_sum_s=statistics.median(
            sum(row["original_predict_s"].values()) for row in records
        ),
        batches=records,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("native_results", type=Path)
    p.add_argument("diagnostics", type=Path)
    p.add_argument("logs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    measurements = {
        precision: summarize(
            args.native_results,
            args.diagnostics / folder,
            args.logs / (folder + ".log"),
            precision,
        )
        for precision, folder in [("fp32", "prodF"), ("bf16", "prodBF")]
    }
    with args.output.open("x") as f:
        json.dump(measurements, f, indent=2, allow_nan=False)
        f.write("\n")
    for precision, record in measurements.items():
        print(precision, {k: v for k, v in record.items() if k.startswith("median")})


if __name__ == "__main__":
    main()
