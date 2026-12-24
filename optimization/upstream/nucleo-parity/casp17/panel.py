"""Pinned public CASP17 prediction records and five-model matching."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path
from typing import Any

SEED = 101
N = 5
RELEASE = "c48a9cb3f3f8977841b53160efa7352deb462c3e"
CHECKPOINT = "88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51"
SOURCE = "b1da2799f9307488a7f88108f465a770497411aa0c3c1264a5e17ccaad2ed3c6"
# Keep the original two-case check stable and opt into longer tests.
QUICK = ("R2454", "R2452")
RIBOZYMES = ("R2350", "R2351", "R2352", "R2353")
# Only RNA geometry is scored. Keep the ligand in each verified input.
HOLO = {
    "R2365": ("complex_gtp_input.json", "CCD_GTP"),
    "R2387": ("bare_input_holo.json", "CCD_NAD"),
    "R2390": ("bare_input_holo.json", "CCD_NMN"),
}
PANELS = {
    "quick": QUICK,
    "r2429": ("R2429",),
    "ribozymes": RIBOZYMES,
    "holo": tuple(HOLO),
}
TARGETS = {
    "R2454": 22,
    "R2452": 51,
    "R2429": 345,
    "R2350": 389,
    "R2351": 389,
    "R2352": 389,
    "R2353": 394,
    "R2365": 60,
    "R2387": 43,
    "R2390": 34,
}
SUMS = {
    "R2454": "66172514b1ae0fcaa25fb89a6cf0f181f020554c814c187f56679ebde46b64e2",
    "R2452": "e1e6d6e511ad1c172477c7b209d397d85bb8ef092030cf1c4a599106bbb8a5d5",
    "R2429": "7b3e87bb7908f32a814b06f45d8abadd30fcd9ac8cae15cd267417d5d3d2def6",
    "R2350": "880c15993bc6d962099866052aecf9f1f0b772aee60c441ca75aa0bd9e442d60",
    "R2351": "d9c49ffd2e91c43240705209b7f431674549acd42f4bcc13c8ef59b7d5545c82",
    "R2352": "9c202e62e05d4a6b4ec104789c919f21dfa9837112fefd48dbec53cff15017ea",
    "R2353": "5048ccefc135c528c12b2f6b359ab99f5da75ab10793a4ec76d3d08d144b62a6",
    "R2365": "82a313d04e1c0603a270006ca82755296f714c23b4d286d8b7a7f8abe0a40c76",
    "R2387": "aba785f177e5f15a2e5599f746dc8eafb0e15462ad7cb531ff340c2baad7326f",
    "R2390": "6d51b5ba724a1b0fbfbab966a72b18d0200e25ca09c8935c96b09e626697885b",
}
CONFIDENCE = ("ranking_score", "ptm", "ptm_rna", "iptm", "plddt", "has_clash")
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


def held_group(target: str, group: str) -> str:
    # CASP held the server set as the expert submission for R2452.
    return "server" if target == "R2452" and group == "expert" else group


def load_panel(
    repo: Path, targets: tuple[str, ...] = QUICK
) -> tuple[list[Row], dict[str, dict[str, list[Path]]]]:
    jobs = []
    submissions: dict[str, dict[str, list[Path]]] = {}
    require(
        bool(targets)
        and len(set(targets)) == len(targets)
        and set(targets) <= TARGETS.keys(),
        "Unknown, empty or repeated target selection",
    )
    for name in targets:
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

        filename, ligand = HOLO.get(name, ("bare_input.json", ""))
        (job,) = json.loads(checked(f"inputs/{filename}").read_bytes())
        require(job["name"] == name, "Incorrect target label")
        rna, *others = job["sequences"]
        expected = [{"ligand": {"ligand": ligand, "count": 1}}] if ligand else []
        require(others == expected, f"Unexpected extra components for {name}")
        seq = rna["rnaSequence"]
        require(
            set(job) == {"name", "sequences"}
            and set(rna) == {"rnaSequence"}
            and set(seq) == {"count", "sequence"}
            and seq["count"] == 1
            and len(seq["sequence"]) == TARGETS[name]
            and set(seq["sequence"]) <= set("ACGU"),
            f"Expected a single RNA chain for {name}",
        )
        jobs.append(job)
        submissions[name] = {}
        for arm, group in GROUPS.items():
            if held_group(name, arm) != arm:
                continue
            submissions[name][arm] = [
                checked(f"{arm}/submission/{name}TS{group}_{i}")
                for i in range(1, N + 1)
            ]
    return jobs, submissions


def summarize_draws(rows: list[Row], samples: int = N) -> Row:
    """The draw-matched gate must use every original and candidate rank once."""
    expected = list(range(samples))
    require(
        [r["draw"] for r in rows] == expected
        and sorted(r["rank"] for r in rows) == expected
        and sorted(r["original_rank"] for r in rows) == expected,
        "Incomplete or duplicated draws or ranks",
    )
    require(
        all(
            0 <= r["tm"] <= 1
            and 0 <= r["c1p"] < math.inf
            and all(0 <= r["abs_delta"][k] < math.inf for k in CONFIDENCE)
            for r in rows
        ),
        "Invalid per-draw measurement",
    )
    return dict(
        min_tm=min(p["tm"] for p in rows),
        max_c1p_rmsd=max(p["c1p"] for p in rows),
        pairs=len(rows),
        matched_ranks=sum(p["rank"] == p["original_rank"] for p in rows),
        max_abs_confidence_delta={
            k: max(p["abs_delta"][k] for p in rows) for k in CONFIDENCE
        },
    )


def match_bundle(matrix: list[list[Row]]) -> Row:
    """Rows are predicted ranks, columns the submitted model numbers."""
    require(
        len(matrix) == N and all(len(row) == N for row in matrix),
        "Expected a 5x5 comparison",
    )

    require(
        all(
            0 <= p["tm"] <= 1 and 0 <= p["c1p"] < math.inf
            for row in matrix
            for p in row
        ),
        "Invalid comparison matrix",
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
