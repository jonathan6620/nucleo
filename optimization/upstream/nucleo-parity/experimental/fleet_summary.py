"""Check per-target fleet results and compare the same public RNAs in paired runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import math
import sys
from collections.abc import Callable
from pathlib import Path
from statistics import fmean, median
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
import fleet
import panel

Row = dict[str, Any]
KEYS = (
    "best5_tm",
    "best5_lddt",
    "best5_gdtts",
    "best5_rmsd",
    "top1_tm",
    "best5_tm_raw",
)
EXTRA = ("top1_tm_raw", "mean75_tm_raw", "best75_tm_raw")
COLUMNS = (
    "target",
    "runner",
    "length",
    "top1_member",
    "fallbacks",
    "tied_members",
    *KEYS,
    *EXTRA,
)
ARMS = ("native", "release")


def valid(value: float, *, distance: bool = False) -> float:
    if not math.isfinite(value) or value < 0 or (not distance and value > 1):
        raise ValueError(f"invalid score {value}")
    return value


def table(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or any(None in r or None in r.values() for r in rows):
        raise ValueError(f"invalid table in {path}")
    return rows


def combine(
    folder: Path,
    n: str,
    runner: str,
    *,
    first_seed: int | None = None,
    rank_checkpoint: Callable[[list[Row]], list[Row]] | None = None,
) -> Row:
    """The raw 75 determine rank. Only the five shipped rows enter relaxed metrics."""
    raw = table(folder / "pool.csv")
    five = sorted(table(folder / "scores.csv"), key=lambda r: int(r["rank"]))
    if len(five) != 5 or any(
        (r["target"], r["runner"]) != (n, runner) for r in raw + five
    ):
        raise ValueError(f"mixed or incomplete scores for {n} {runner}")
    pool: list[Row] = [
        {
            "member": r["member"],
            "index": int(r["sample"]),
            "seed": int(r["seed"]),
            "plddt": float(r["plddt"]),
            "rank": int(r["rank"]),
            "raw_tm": valid(float(r["raw_tm"])),
        }
        for r in raw
    ]
    if rank_checkpoint is None:
        selected = fleet.ship(pool, first_seed=first_seed)
    else:
        if first_seed is not None:
            raise ValueError("the checkpoint and fleet seed schedules differ")
        selected = rank_checkpoint(pool)[:5]
    if sorted(r["rank"] for r in pool) != [0] * 70 + list(range(1, 6)):
        raise ValueError("expected five distinct ranks")
    tied: set[str] = set()
    for rank, (pick, row) in enumerate(zip(selected, five, strict=True), 1):
        if (
            pick["rank"] != rank
            or int(row["rank"]) != rank
            or (
                pick["member"],
                pick["seed"],
                pick["index"],
                pick["plddt"],
                pick["raw_tm"],
            )
            != (
                row["member"],
                int(row["seed"]),
                int(row["sample"]),
                float(row["plddt"]),
                float(row["raw_tm"]),
            )
        ):
            raise ValueError(
                f"score disagrees with raw pLDDT selection for {n} at rank {rank}"
            )
        if row["relax_status"] not in ("ok", "openmm_failed"):
            raise ValueError(f"invalid relaxation for {n}")
        for stage in ("raw", "relaxed"):
            for metric in ("tm", "lddt_ost", "gdtts_ost", "rmsd_allatom_kabsch"):
                valid(
                    float(row[f"{stage}_{metric}"]), distance=metric.startswith("rmsd")
                )
        if (
            sum(
                r["member"] == pick["member"] and r["plddt"] == pick["plddt"]
                for r in pool
            )
            > 1
        ):
            tied.add(pick["member"])
    return {
        "target": n,
        "runner": runner,
        "length": fleet.length(n),
        "top1_member": selected[0]["member"],
        "fallbacks": sum(r["relax_status"] == "openmm_failed" for r in five),
        "tied_members": len(tied),
        "best5_tm": max(float(r["relaxed_tm"]) for r in five),
        "best5_lddt": max(float(r["relaxed_lddt_ost"]) for r in five),
        "best5_gdtts": max(float(r["relaxed_gdtts_ost"]) for r in five),
        "best5_rmsd": min(float(r["relaxed_rmsd_allatom_kabsch"]) for r in five),
        "top1_tm": float(five[0]["relaxed_tm"]),
        "best5_tm_raw": max(r["raw_tm"] for r in selected),
        "top1_tm_raw": selected[0]["raw_tm"],
        "mean75_tm_raw": round(fmean(r["raw_tm"] for r in pool), 8),
        "best75_tm_raw": max(r["raw_tm"] for r in pool),
    }


def read(
    path: Path,
    *,
    targets: set[str] | None = None,
    arms: tuple[str, ...] = ARMS,
    members: tuple[str, ...] = fleet.MEMBERS,
) -> dict[str, dict[str, Row]]:
    expected = set(panel.PANEL) if targets is None else targets
    out: dict[str, dict[str, Row]] = {a: {} for a in arms}
    for r in table(path):
        n, a = r["target"], r["runner"]
        if (
            tuple(r) != COLUMNS
            or n not in expected
            or a not in arms
            or n in out[a]
            or int(r["length"]) != fleet.length(n)
            or r["top1_member"] not in members
            or not all(0 <= int(r[k]) <= 5 for k in ("tied_members", "fallbacks"))
        ):
            raise ValueError(f"invalid fleet row for {n} {a}")
        v = {k: valid(float(r[k]), distance=k == "best5_rmsd") for k in KEYS + EXTRA}
        if (
            v["top1_tm"] > v["best5_tm"]
            or not v["top1_tm_raw"] <= v["best5_tm_raw"] <= v["best75_tm_raw"]
            or v["mean75_tm_raw"] > v["best75_tm_raw"]
        ):
            raise ValueError(f"inconsistent TM values for {n} {a}")
        out[a][n] = {**r, **v}
    if any(set(rows) != expected for rows in out.values()):
        raise ValueError("expected complete public panels")
    return out


def published(
    *, targets: set[str] | None = None, model: str = "nucleo_casp_fleet"
) -> dict[str, Row]:
    expected = set(panel.PANEL) if targets is None else targets
    data = ROOT / "evals/paper_results/per_target.tsv"
    if (
        hashlib.sha256(data.read_bytes()).hexdigest()
        != "545409118c963e5407374c4e6515ee403698d5a955e5c2d09b751d98b7edfdc8"
    ):
        raise ValueError("published per-target table changed")
    out = {}
    with data.open(newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            n = r["target"].upper()
            if r["model"] == model and n in expected:
                if int(r["n_structures"]) != 75 or n in out:
                    raise ValueError(f"invalid published row for {n}")
                out[n] = {
                    k: valid(float(r[k]), distance=k == "best5_rmsd") for k in KEYS
                }
    if set(out) != expected:
        raise ValueError("incomplete published subset")
    return out


def compare(first: dict[str, Row], second: dict[str, Row], metric: str) -> Row:
    if set(first) != set(second) or not first:
        raise ValueError("need the same targets for a paired comparison")
    sys.path.insert(0, str(ROOT))
    stats = importlib.import_module("evals.lib.stats")
    if (
        not stats.__file__
        or Path(stats.__file__).resolve() != ROOT / "evals/lib/stats.py"
    ):
        raise ValueError("unexpected bootstrap implementation")
    ids = sorted(first)
    diffs = [first[n][metric] - second[n][metric] for n in ids]
    lo, hi = stats.cluster_boot(diffs, n=10000, seed=0, unit="target")
    return {
        "metric": metric,
        "n": len(ids),
        "first": fmean(first[n][metric] for n in ids),
        "second": fmean(second[n][metric] for n in ids),
        "delta": fmean(diffs),
        "lower": lo,
        "upper": hi,
        "median_abs": median(map(abs, diffs)),
        "higher": sum(d > 0 for d in diffs),
        "lower_count": sum(d < 0 for d in diffs),
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=HERE / "fleet_results.csv")
    cli.add_argument(
        "--collect", type=Path, help="score root with runner/target/{scores,pool}.csv"
    )
    cli.add_argument("--reference", choices=("release", "published"), default="release")
    args = cli.parse_args()
    if args.collect:
        rows = [combine(args.collect / a / n, n, a) for n in panel.PANEL for a in ARMS]
        with args.results.open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    results = read(args.results)
    native = results["native"]
    other = published() if args.reference == "published" else results["release"]
    print(
        f"Native minus {args.reference}, {len(native)} paired targets. Lower RMSD is better."
    )
    for k in KEYS + (EXTRA if args.reference == "release" else ()):
        row = compare(native, other, k)
        print(
            "{metric:16s} {first:.4f}  {second:.4f}  delta {delta:+.4f}  95% CI [{lower:+.4f}, {upper:+.4f}]  median |delta| {median_abs:.4f}".format(
                **row
            )
        )
    print("Target    delta TM    delta lDDT    delta top-1 TM")
    for n in sorted(native):
        print(
            f"{n:8s}",
            *(
                f"{native[n][k] - other[n][k]:+11.4f}"
                for k in ("best5_tm", "best5_lddt", "top1_tm")
            ),
        )


if __name__ == "__main__":
    main()
