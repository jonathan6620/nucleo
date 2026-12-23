"""Pinned public CASP17 prediction records and five-model matching."""

from __future__ import annotations

import hashlib
import itertools
import json
import statistics
from pathlib import Path
from typing import Any

SEED = 101
N = 5
RELEASE = "c48a9cb3f3f8977841b53160efa7352deb462c3e"
CHECKPOINT = "88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51"
SOURCE = "b1da2799f9307488a7f88108f465a770497411aa0c3c1264a5e17ccaad2ed3c6"
# The two final uncancelled R targets. R2452's expert entry duplicates the server.
TARGETS = {"R2454": 22, "R2452": 51}
SUMS = {
    "R2454": "66172514b1ae0fcaa25fb89a6cf0f181f020554c814c187f56679ebde46b64e2",
    "R2452": "e1e6d6e511ad1c172477c7b209d397d85bb8ef092030cf1c4a599106bbb8a5d5",
}
GROUPS = {"base": "488", "server": "859", "expert": "820"}
Row = dict[str, Any]


def require(ok: object, failure: str) -> None:
    if not ok:
        raise ValueError(failure)


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path: Path, data: object) -> None:
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def load_panel(repo: Path) -> tuple[list[Row], dict[str, dict[str, list[Path]]]]:
    jobs = []
    submissions: dict[str, dict[str, list[Path]]] = {}
    for name in TARGETS:
        folder = repo / "casp17" / name
        sums = folder / "SHA256SUMS"
        require(sha(sums) == SUMS[name], f"Unrecognized manifest for {name}")
        hashes = {}
        for line in sums.read_text().splitlines():
            digest, filename = line.split(maxsplit=1)
            hashes[Path(filename)] = digest

        def checked(relative: str) -> Path:
            file = folder / relative
            require(sha(file) == hashes[Path(relative)], f"Digest mismatch for {file}")
            return file

        (job,) = json.loads(checked("inputs/bare_input.json").read_bytes())
        require(job["name"] == name, "Incorrect target label")
        jobs.append(job)
        submissions[name] = {}
        for arm, group in GROUPS.items():
            if name == "R2452" and arm == "expert":
                continue
            submissions[name][arm] = [
                checked(f"{arm}/submission/{name}TS{group}_{i}")
                for i in range(1, N + 1)
            ]
    return jobs, submissions


def match_bundle(matrix: list[list[Row]]) -> Row:
    """Rows are predicted ranks, columns the submitted model numbers."""
    require(
        len(matrix) == N and all(len(row) == N for row in matrix),
        "Expected a 5x5 comparison",
    )

    # Ties in the printed TM sum use lower RMSD, then input order.
    def key(order: tuple[int, ...]) -> tuple[int, float]:
        pairs = [matrix[i][j] for j, i in enumerate(order)]
        return sum(round(p["tm"] * 100000) for p in pairs), -sum(
            p["c1p"] for p in pairs
        )

    order = max(itertools.permutations(range(N)), key=key)
    pairs = [matrix[i][j] for j, i in enumerate(order)]
    return dict(
        top1=matrix[0][0],
        rank_matched_tm=round(
            statistics.fmean(matrix[i][i]["tm"] for i in range(N)), 7
        ),
        one_to_one_tm=round(statistics.fmean(p["tm"] for p in pairs), 7),
        one_to_one_mean_c1p=round(statistics.fmean(p["c1p"] for p in pairs), 6),
        one_to_one_worst_c1p=max(p["c1p"] for p in pairs),
        candidate_rank_for_submission=list(order),
        rank_equivalent=all(
            matrix[i][i]["tm"] >= 0.9999 and matrix[i][i]["c1p"] <= 0.05
            for i in range(N)
        ),
        matrix=matrix,
    )
