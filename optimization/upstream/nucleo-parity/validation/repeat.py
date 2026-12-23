"""Measure variation between two independent reference processes by draw."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pairs import check_pair, order, read, require, verify  # noqa: E402


def draw_files(
    folder: Path, record: dict[str, Any], name: str
) -> list[tuple[int, Path, str]]:
    seed = record["seed"]
    n = record["samples"]
    original = folder / "output" / name / f"seed_{seed}" / "predictions"
    raw = folder / "trace" / name / "coords.bin"
    verify(raw, record["cases"][name]["coordinates"])
    paths = []
    hashes = []
    for i in range(n):
        path = original / f"{name}_seed_{seed}_sample_{i}.cif"
        digest = record["cases"][name]["files"][f"sample_{i}.cif"]
        verify(path, digest)
        paths.append(path)
        hashes.append(digest)
    return [(rank, paths[rank], hashes[rank]) for rank in order(raw, paths)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--benchmark", type=Path, default=Path("quality/benchmark"))
    args = p.parse_args()
    sys.path[:0] = [str(args.benchmark.resolve()), str(Path("quality/lib").resolve())]
    first = read(args.first / "result.json")
    second = read(args.second / "result.json")
    for key in (
        "runner",
        "checkpoint_sha256",
        "probe",
        "sources",
        "seed",
        "samples",
        "dtype",
        "cudnn_tf32",
        "ordered",
        "torch",
    ):
        require(first[key] == second[key], f"Reference mismatch for {key}")
    for key in ("chunk_size", "allocator_mib"):
        require(first.get(key) == second.get(key), f"Reference mismatch for {key}")
    require(first["status"] == second["status"] == "passed", "Failed reference")
    rows = []
    for name in first["cases"]:
        a = draw_files(args.first, first, name)
        b = draw_files(args.second, second, name)
        for i, ((r1, p1, h1), (r2, p2, h2)) in enumerate(zip(a, b, strict=True)):
            pair = check_pair(p1, p2)
            rows.append(
                dict(
                    target=name,
                    seed=first["seed"],
                    draw=i,
                    rank=[r1, r2],
                    same=h1 == h2,
                    tm=pair["tm"],
                    rmsd=pair["rmsd_c1p_kabsch"],
                )
            )
    summary = dict(
        pairs=len(rows),
        identical=sum(i["same"] for i in rows),
        mean_tm=sum(i["tm"] for i in rows) / len(rows),
        minimum_tm=min(i["tm"] for i in rows),
        mean_c1p_rmsd=sum(i["rmsd"] for i in rows) / len(rows),
        max_c1p_rmsd=max(i["rmsd"] for i in rows),
        same_rank=sum(i["rank"][0] == i["rank"][1] for i in rows),
    )
    print(summary)
    with args.output.open("x") as f:
        json.dump(
            dict(
                dtype=first["dtype"],
                runner=first["runner"],
                probe=first["probe"],
                summary=summary,
                rows=rows,
            ),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
