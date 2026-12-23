"""Verify the adapter's ranked mmCIF against original CIFs and native draw labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pairs import check_pair, order, read, require, sha, verify  # noqa: E402


def check(output: Path, reference: Path, other: Path | None) -> dict[str, Any]:
    manifest = read(output / "manifest.json")
    cmd = manifest["command"]
    require("--f32" in cmd, "Expected the FP32 adapter")
    verify(Path(cmd[0]), manifest["binary"])
    record = read(reference / "result.json")
    require(record["status"] == "passed", "Incomplete reference")
    seed = record["seed"]
    samples = record["samples"]
    measured = []
    for name, case in record["cases"].items():
        base = reference / "output" / name / f"seed_{seed}" / "predictions"
        folder = output / name / f"seed_{seed}" / "predictions"
        stem = f"{name}_seed_{seed}_"
        cifs = [base / f"{stem}sample_{rank}.cif" for rank in range(samples)]
        for rank, cif in enumerate(cifs):
            verify(cif, case["files"][f"sample_{rank}.cif"])
        raw = reference / "trace" / name / "coords.bin"
        if "coordinates" in case:
            verify(raw, case["coordinates"])
        indices = order(raw, cifs)
        for draw, rank in enumerate(indices):
            source = cifs[rank]
            dest = folder / source.name
            (row,) = (
                r
                for r in manifest["samples"]
                if r["target"] == name and r["seed"] == seed and r["rank"] == rank
            )
            require(row["draw"] == draw, "Rank mismatch")
            orig = (
                output
                / "_native"
                / name
                / str(seed)
                / (f"fold_sample{draw}.cif" if samples > 1 else "fold.cif")
            )
            verify(dest, sha(orig))
            summary = read(folder / f"{stem}summary_confidence_sample_{rank}.json")
            require(
                summary["ranking_score"] == row["score"]
                and summary["plddt"] == summary["mean_plddt"],
                "Summary mismatch",
            )
            pair = check_pair(dest, source)
            require(pair["identity"] == 1 and pair["coverage"] == 1, "Partial coverage")
            require(all(a == b for a, b in pair["chain_map"]), "Wrong chain")
            require(
                pair["tm"] >= 0.9999 and pair["rmsd_c1p_kabsch"] <= 0.05,
                "Coordinate mismatch",
            )
            measured.append(
                dict(
                    target=name,
                    rank=rank,
                    draw=draw,
                    chains=pair["chain_map"],
                    tm=pair["tm"],
                    rmsd=pair["rmsd_c1p_kabsch"],
                )
            )
    repeated = 0
    if other:
        for row in manifest["samples"]:
            name = row["target"]
            if name in record["cases"]:
                continue
            require(row["seed"] == seed, "Unexpected seed in the comparison")
            sub = Path(name) / f"seed_{seed}" / "predictions"
            for filename in (
                f"{name}_seed_{seed}_sample_{row['rank']}.cif",
                f"{name}_seed_{seed}_summary_confidence_sample_{row['rank']}.json",
            ):
                verify(output / sub / filename, sha(other / sub / filename))
                repeated += 1
    return dict(
        binary=manifest["binary"],
        release=record["runner"],
        seed=seed,
        compared_predictions=measured,
        repeated_files=repeated,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("receipt", type=Path)
    p.add_argument("--other", type=Path)
    p.add_argument("--benchmark", type=Path, default=Path("quality/benchmark"))
    args = p.parse_args()
    sys.path[:0] = [str(args.benchmark.resolve()), str(Path("quality/lib").resolve())]
    data = check(args.output, args.reference, args.other)
    print(
        "Matched",
        len(data["compared_predictions"]),
        "predictions and",
        data["repeated_files"],
        "prior files",
    )
    with args.receipt.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
