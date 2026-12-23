"""Audit the local output files and summarize order-balanced native timings."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path
from typing import Any

FOLD = re.compile(
    r"^fold 1: trunk ([\d.]+) ms \(10 passes\), diffusion ([\d.]+) ms "
    r"\(200 steps x (\d+)\), confidence ([\d.]+) ms, total ([\d.]+) ms$",
    re.MULTILINE,
)


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(dest: Path, binary: str) -> dict[str, Any]:
    receipt = json.loads((dest / "receipt.json").read_bytes())
    guard = receipt["guard"]
    if (
        "error" in receipt
        or guard["min_free_mib"] < 1024
        or not guard["maps_checked"]
        or receipt["binary"] != binary
        or receipt["wall_s"] <= 0
    ):
        raise ValueError(
            f"Failed run, changed binary or incomplete monitoring in {dest}"
        )
    outputs = {
        str(p.relative_to(dest)): sha(p)
        for p in sorted(dest.glob("*/*"))
        if p.is_file()
    }
    if not outputs or outputs != receipt["outputs"]:
        raise ValueError(f"Output inventory changed in {dest}")
    timing = FOLD.findall((dest / "log").read_text())
    if len(timing) != len(receipt["jobs"]):
        raise ValueError(f"Incomplete fold timing in {dest}")
    rows = []
    for i, ((job, input_hash), (t, d, n, c, f)) in enumerate(
        zip(receipt["jobs"], timing, strict=True)
    ):
        prefix = f"{i:02d}-{job}/"
        files = {
            k[len(prefix) :]: v for k, v in outputs.items() if k.startswith(prefix)
        }
        if (
            sha(dest.parent.parent / "inputs" / f"{job}.json") != input_hash
            or "fold.pdb" not in files
            or len(files) != {1: 3, 5: 19}[int(n)]
        ):
            raise ValueError(f"Input or output mismatch for {prefix} in {dest}")
        names = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
        rows.append(
            [
                job,
                int(n),
                float(t),
                float(d),
                float(c),
                float(f),
                hashlib.sha256(names).hexdigest(),
            ]
        )
    settings = [
        s
        for s in receipt["command"][1:]
        if not s.startswith(("--job=", "--out=", "--batch="))
    ]
    return dict(
        settings=settings,
        jobs=receipt["jobs"],
        rows=rows,
        files=outputs,
        wall_ms=round(receipt["wall_s"] * 1000, 2),
        free=guard["min_free_mib"],
    )


def comparison(a: list[float], b: list[float]) -> dict[str, float | int]:
    deltas = [100 * (1 - y / x) for x, y in zip(a, b, strict=True)]
    return {
        "reference_ms": round(statistics.median(a), 2),
        "candidate_ms": round(statistics.median(b), 2),
        "median_paired_reduction_pct": round(statistics.median(deltas), 3),
        "wins": sum(d > 0 for d in deltas),
        "pairs": len(deltas),
    }


def collect(root: Path, prefix: str, count: int, builds: list[str]) -> dict[str, Any]:
    if len(builds) != 2 or len(set(builds)) != 2 or count < 2 or count % 2:
        raise ValueError("Expected two builds and an even number of pairs")
    binaries = {v: sha(root / v / "cf-af3") for v in builds}
    if len(set(binaries.values())) != 2:
        raise ValueError("The builds must differ")
    pairs = []
    wall: list[list[float]] = [[], []]
    by_job: dict[str, list[list[float]]] = {}
    files_seen: dict[str, str] = {}
    inputs: dict[str, str] = {}
    matched = 0
    previous = 0
    expected: list[str] = []
    first_jobs: list[str] = []
    for i in range(count):
        for v in builds if i % 2 == 0 else builds[::-1]:
            stamp = (
                (root / "results" / f"{prefix}-{i}-{v}" / "receipt.json")
                .stat()
                .st_mtime_ns
            )
            if stamp <= previous:
                raise ValueError(f"Order mismatch in pair {i}")
            previous = stamp
        runs = [
            read(root / "results" / f"{prefix}-{i}-{v}", binaries[v]) for v in builds
        ]
        for key in ("settings", "jobs", "files"):
            if runs[0][key] != runs[1][key]:
                raise ValueError(f"Pair {i} differs in {key}")
        matched += len(runs[0]["files"])
        samples = runs[0]["rows"][0][1]
        if i == 0:
            first_jobs = [j[0] for j in runs[0]["jobs"]]
            if first_jobs not in (["9CFN", "9NAM", "9E75"], ["p032", "p064", "p096"]):
                raise ValueError("Unknown benchmark workload")
            expected = [
                "--model=nucleo1",
                f"--weights={root.resolve()}/weights/converted",
                "--defaults",
                "--steps=200",
                "--recycles=9",
                f"--samples={samples}",
                "--seed=404",
            ]
        rotation = (i // 2) % 3
        if [j[0] for j in runs[0]["jobs"]] != first_jobs[-rotation:] + first_jobs[
            :-rotation
        ]:
            raise ValueError(f"Unexpected job order in pair {i}")
        if runs[0]["settings"] != expected or f"--samples={samples}" not in expected:
            raise ValueError("Settings changed during the comparison")
        if len(runs[0]["files"]) != 3 * {1: 3, 5: 19}[samples]:
            raise ValueError("Incomplete output set")
        for j, run in enumerate(runs):
            wall[j].append(run["wall_ms"])
            for (name, sha_in), row in zip(run["jobs"], run["rows"], strict=True):
                if (
                    row[1] != samples
                    or inputs.setdefault(name, sha_in) != sha_in
                    or files_seen.setdefault(name, row[-1]) != row[-1]
                ):
                    raise ValueError(f"Inconsistent input or outputs for {name}")
                by_job.setdefault(name, [[], []])[j].append(row[5])
        pairs.append(
            {
                "first": builds[i % 2],
                "wall_ms": [r["wall_ms"] for r in runs],
                "minimum_free_mib": [r["free"] for r in runs],
                "folds": [
                    [a[0], a[2:6], b[2:6]]
                    for a, b in zip(runs[0]["rows"], runs[1]["rows"], strict=True)
                ],
            }
        )
    return dict(
        prefix=prefix,
        builds=builds,
        binary_sha256=binaries,
        inputs_sha256=inputs,
        samples=samples,
        output_list_sha256=files_seen,
        matched_files=matched,
        aggregate=comparison(*wall),
        folds={k: comparison(*v) for k, v in sorted(by_job.items())},
        phase_order_ms=["trunk", "diffusion", "confidence", "total"],
        pairs=pairs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prefix")
    p.add_argument("count", type=int)
    p.add_argument("builds", nargs=2)
    a = p.parse_args()
    print(
        json.dumps(
            collect(a.root, a.prefix, a.count, a.builds),
            sort_keys=True,
            separators=(",", ":"),
        )
    )
