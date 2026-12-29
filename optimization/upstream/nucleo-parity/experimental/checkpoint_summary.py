"""Compare matched production runs of the post-CASP checkpoint on five CASP17 RNAs."""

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
import checkpoint_server as post
import fleet_summary as fs


def collect(folder: Path, dest: Path) -> None:
    rows = [
        fs.combine(folder / a / n, n, a, rank_checkpoint=post.ranked)
        for n in post.TARGETS
        for a in fs.ARMS
    ]
    with dest.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fs.COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    data = fs.read(path, targets=set(post.TARGETS), members=(post.MODEL,))
    if any(
        int(v["tied_members"]) > 1
        for runners in data.values()
        for v in runners.values()
    ):
        raise ValueError("expected a single checkpoint")
    return data


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--collect", type=Path, help="folder containing RUNNER/TARGET/{pool,scores}.csv"
    )
    cli.add_argument("--results", type=Path)
    args = cli.parse_args()
    if args.collect:
        if not args.results:
            cli.error("choose a fresh --results file for --collect")
        collect(args.collect, args.results)
    data = read(args.results or HERE / "checkpoint_results.csv")
    ids = json.loads((HERE / "casp17_server.json").read_bytes())
    pub = fs.published(targets=set(post.TARGETS), model=post.MODEL)
    print("target,metric,native,release,native_minus_release,published_post_casp")
    for cases in (post.TARGETS, *((n,) for n in post.TARGETS)):
        label = ids[cases[0]]["casp"] if len(cases) == 1 else "mean"
        for k in fs.KEYS + fs.EXTRA:
            a, b = (fmean(data[arm][n][k] for n in cases) for arm in fs.ARMS)
            table = f"{fmean(pub[n][k] for n in cases):.5f}" if k in fs.KEYS else ""
            print(f"{label},{k},{a:.5f},{b:.5f},{a - b:+.5f},{table}")


if __name__ == "__main__":
    main()
