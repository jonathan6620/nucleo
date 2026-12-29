"""Recompute the matched CASP17 comparison from compact results or fresh score tables."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import fmean
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fleet
import fleet_summary as fs

Row = dict[str, Any]
FIRST = (101, 201, 301)
ARMS = ("native", "release", "shared")
CASES: dict[str, Row] = json.loads((HERE / "casp17_server.json").read_bytes())
COLUMNS = ("first_seed", "casp", "pdb", *fs.COLUMNS, "top1_lddt")
METRICS = (*fs.KEYS, *fs.EXTRA, "top1_lddt")
Key = tuple[int, str, str]


def combinations() -> list[Key]:
    """The shared-entity build is a separate control on the homodimer only."""
    return [
        (seed, n, arm)
        for seed in FIRST
        for n in fleet.SERVER
        for arm in ARMS
        if arm != "shared" or n == fleet.DIMER
    ]


def collect(folder: Path, first: int, n: str, arm: str) -> Row:
    """Independently reconstruct the five choices from the 75 raw rows."""
    if (first, n, arm) not in combinations():
        raise ValueError("unknown target, seed group or runner")
    runner = "native" if arm == "shared" else arm
    row = fs.combine(folder, n, runner, first_seed=first)
    top = next(r for r in fs.table(folder / "scores.csv") if int(r["rank"]) == 1)
    return {
        "first_seed": first,
        "casp": CASES[n]["casp"],
        "pdb": CASES[n]["pdb"],
        **row,
        "runner": arm,
        "top1_lddt": float(top["relaxed_lddt_ost"]),
    }


def validate(rows: list[Row]) -> dict[Key, Row]:
    out: dict[Key, Row] = {}
    expected = set(combinations())
    for r in rows:
        n, arm = r["target"], r["runner"]
        key = int(r["first_seed"]), n, arm
        if (
            tuple(r) != COLUMNS
            or key not in expected
            or key in out
            or (r["casp"], r["pdb"]) != (CASES[n]["casp"], CASES[n]["pdb"])
            or int(r["length"]) != fleet.length(n)
            or r["top1_member"] not in fleet.MEMBERS
            or not all(0 <= int(r[k]) <= 5 for k in ("tied_members", "fallbacks"))
        ):
            raise ValueError(f"invalid or duplicate result for {key}")
        v = {k: fs.valid(float(r[k]), distance=k == "best5_rmsd") for k in METRICS}
        if (
            v["top1_tm"] > v["best5_tm"]
            or v["top1_lddt"] > v["best5_lddt"]
            or not v["top1_tm_raw"] <= v["best5_tm_raw"] <= v["best75_tm_raw"]
            or v["mean75_tm_raw"] > v["best75_tm_raw"]
        ):
            raise ValueError(f"inconsistent result for {key}")
        out[key] = {**r, **v}
    if out.keys() != expected:
        raise ValueError(f"missing results for {sorted(expected - out.keys())}")
    return out


def write(path: Path, rows: list[Row]) -> None:
    validate(rows)
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(
    data: dict[Key, Row], arm: str, names: tuple[str, ...], metric: str
) -> float:
    """Average over three repetitions within each RNA, then equally over RNAs."""
    return fmean(fmean(data[first, n, arm][metric] for first in FIRST) for n in names)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--collect",
        type=Path,
        help="root with FIRST/metrics/RUNNER/TARGET/{pool,scores}.csv",
    )
    cli.add_argument(
        "--results",
        type=Path,
        help="compact table to read, or fresh destination with --collect",
    )
    args = cli.parse_args()
    path = args.results or HERE / "casp17_results.csv"
    if args.collect:
        if not args.results:
            cli.error("--collect needs a fresh --results path")
        rows = [
            collect(args.collect / str(first) / "metrics" / arm / n, first, n, arm)
            for first, n, arm in combinations()
        ]
        write(path, rows)
    data = validate(fs.table(path))
    print("target,metric,native,release,native_minus_release,shared_control")
    for names in [fleet.SERVER, *((n,) for n in fleet.SERVER)]:
        label = "mean" if len(names) > 1 else CASES[names[0]]["casp"]
        for metric in METRICS:
            first, second = (summarize(data, arm, names, metric) for arm in fs.ARMS)
            extra = ""
            if names == (fleet.DIMER,):
                extra = f"{summarize(data, 'shared', names, metric):.5f}"
            print(
                f"{label},{metric},{first:.5f},{second:.5f},{first - second:+.5f},{extra}"
            )


if __name__ == "__main__":
    main()
