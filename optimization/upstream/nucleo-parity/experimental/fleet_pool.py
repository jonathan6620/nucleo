"""Diagnose fleet selection with raw TM after all five predictions have been fixed."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fleet
import panel

Row = dict[str, Any]


def measure(
    root: Path, references: Path, features: Path, run: Path, n: str, arm: str
) -> list[Row]:
    saved = json.loads((run / "selected.json").read_bytes())
    if fleet.select(features, run, n, arm) != saved:
        raise ValueError(f"predictions or selection changed for {n}")
    rows = [r for m in fleet.MEMBERS for r in fleet.draws(features, run / m, n, m, arm)]
    if fleet.ship(rows) != saved["top"]:
        raise ValueError("unexpected member order")
    ranks = {r["model"]: i for i, r in enumerate(saved["top"], 1)}
    spec = fleet.reference(n)
    panel.checked(references, spec)
    sys.path.insert(0, str(root / "benchmark"))
    scorer = importlib.import_module("scoring.score")
    if (
        not scorer.__file__
        or Path(scorer.__file__).resolve()
        != (root / "benchmark/scoring/score.py").resolve()
    ):
        raise ValueError("use the requested Nucleo checkout")
    data = []
    for row in rows:
        model = run / row["model"]
        if hashlib.sha256(model.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"model changed in {model}")
        rec = scorer.score_pair(
            model, references / spec["path"], target_key=n, tm_only=True
        )
        if not (
            rec.tm.is_ok
            and rec.tm_seqid.is_ok
            and float(rec.tm_seqid) == 1
            and rec.n_model_res == fleet.length(n)
            and rec.n_model_chains == rec.n_ref_chains == fleet.chains(n)
            and rec.identity >= 0.85
            and rec.coverage >= 0.85
            and math.isfinite(float(rec.tm))
            and 0 <= float(rec.tm) <= 1
        ):
            raise ValueError(f"invalid raw score for {model}")
        data.append(
            {
                "target": n,
                "runner": arm,
                "member": row["member"],
                "seed": row["seed"],
                "sample": row["index"],
                "plddt": row["plddt"],
                "rank": ranks.get(row["model"], 0),
                "raw_tm": float(rec.tm),
            }
        )
    return data


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--nucleo", type=Path, default=HERE.parents[3])
    cli.add_argument("--references", type=Path)
    cli.add_argument("--features", required=True, type=Path)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--runner", choices=("native", "release"), required=True)
    cli.add_argument("targets", nargs="*", metavar="ID")
    args = fleet.parse_options(cli)
    names = args.targets or list(panel.PANEL)
    if len(set(names)) != len(names) or set(names) - fleet.with_reference():
        cli.error("use distinct public panel IDs")
    for n in names:
        data = measure(
            args.nucleo,
            (args.references or args.nucleo),
            args.features,
            args.run / n,
            n,
            args.runner,
        )
        folder = args.out / n
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "pool.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        print(
            n,
            args.runner,
            "raw TM, best of selected five",
            max(r["raw_tm"] for r in data if r["rank"]),
            "best available",
            max(r["raw_tm"] for r in data),
            flush=True,
        )


if __name__ == "__main__":
    main()
