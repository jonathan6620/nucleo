"""Score confidence-selected post-CASP models against the five public server references."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import checkpoint_server as post
import fleet
import panel
import score_fleet

Row = dict[str, Any]


def pool(
    root: Path, refs: Path, run: Path, n: str, arm: str, top: list[Row]
) -> list[Row]:
    rows = post.ranked(post.draws(run, n, arm))
    if rows[:5] != top:
        raise ValueError(f"raw ranking changed for {n}")
    sys.path.insert(0, str(root / "benchmark"))
    scoring = importlib.import_module("scoring.score")
    if (
        not scoring.__file__
        or Path(scoring.__file__).resolve() != root / "benchmark/scoring/score.py"
    ):
        raise ValueError("unexpected benchmark module")
    spec = fleet.reference(n)
    panel.checked(refs, spec)
    result = []
    for i, r in enumerate(rows, 1):
        path = run / r["model"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError("raw predictions changed")
        rec = scoring.score_pair(path, refs / spec["path"], target_key=n, tm_only=True)
        if not (
            rec.tm.is_ok
            and 0 <= float(rec.tm) <= 1
            and rec.tm_seqid.is_ok
            and float(rec.tm_seqid) == 1
            and rec.n_model_res == fleet.length(n)
            and rec.n_model_chains == rec.n_ref_chains == fleet.chains(n)
            and rec.identity >= 0.85
            and rec.coverage >= 0.85
        ):
            raise ValueError(f"unexpected raw alignment in {n}")
        result.append(
            {
                "target": n,
                "runner": arm,
                "member": post.MODEL,
                "seed": r["seed"],
                "sample": r["index"],
                "plddt": r["plddt"],
                "rank": i if i <= 5 else 0,
                "raw_tm": float(rec.tm),
            }
        )
    return result


def write(path: Path, rows: list[Row]) -> None:
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(
    root: Path,
    refs: Path,
    run: Path,
    out: Path,
    n: str,
    arm: str,
    top: list[Row],
    workers: int,
) -> None:
    if n not in post.TARGETS or len(top) != 5 or not 1 <= workers <= 5:
        raise ValueError(
            "expected five choices, a server target and one to five workers"
        )
    out.mkdir(parents=True)
    raw = pool(root, refs, run, n, arm, top)
    write(out / "pool.csv", raw)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        pending = []
        for rank, choice in enumerate(top, 1):
            dest = out / str(rank)
            dest.mkdir()
            pending.append(
                executor.submit(
                    score_fleet.evaluate_one,
                    root,
                    refs,
                    run,
                    dest,
                    n,
                    arm,
                    rank,
                    choice,
                )
            )
        scores = [future.result() for future in pending]
    for i, row in enumerate(scores):
        if not math.isclose(row["raw_tm"], raw[i]["raw_tm"], rel_tol=0, abs_tol=1e-12):
            raise ValueError("disagreement between raw and full score")
    write(out / "scores.csv", scores)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--nucleo", type=Path, required=True)
    cli.add_argument("--references", type=Path)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--features", type=Path, required=True)
    cli.add_argument("--runner", choices=["native", "release"], required=True)
    cli.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    os.environ.update(
        OPENMM_DEFAULT_PLATFORM="CPU", OPENMM_CPU_THREADS="1", CUDA_VISIBLE_DEVICES="-1"
    )
    root = args.nucleo.resolve()
    refs = (args.references or root).resolve()
    saved = json.loads((args.run / "selected.json").read_bytes())
    if post.selection(args.features, args.run, args.runner) != saved:
        raise ValueError("input or predictions changed after selection")
    for n in post.TARGETS:
        score(
            root,
            refs,
            args.run,
            args.out / n,
            n,
            args.runner,
            saved["targets"][n]["top"],
            args.workers,
        )
        print(n, args.runner, "verified 75, scored five", flush=True)


if __name__ == "__main__":
    main()
