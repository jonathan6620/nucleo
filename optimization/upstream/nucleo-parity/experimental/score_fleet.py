"""Evaluate the five confidence-selected public fleet structures, including OpenMM fallbacks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fleet
import panel

Row = dict[str, Any]
KEYS = ("tm", "lddt_ost", "gdtts_ost", "rmsd_allatom_kabsch")
RECIPE = {
    "recipe": "openmm",
    "model_family": "v1",
    "openmm_iter": 100,
    "use_phenix_for_clash": False,
}


def scores(rec: Any, n: str) -> dict[str, float]:
    if not (
        rec.tm_seqid.is_ok
        and float(rec.tm_seqid) == 1.0
        and rec.n_model_res == fleet.length(n)
        and rec.n_model_chains == rec.n_ref_chains == fleet.chains(n)
        and rec.identity >= 0.85
        and rec.coverage >= 0.85
    ):
        raise ValueError(f"unexpected alignment for {n}")
    out = {}
    for key in KEYS:
        result = getattr(rec, key)
        if not result.is_ok:
            raise ValueError(f"missing {key} for {n}: {result}")
        val = float(result)
        if (
            not math.isfinite(val)
            or val < 0
            or (key != "rmsd_allatom_kabsch" and val > 1)
        ):
            raise ValueError(f"invalid {key} for {n}")
        out[key] = val
    return out


def evaluate_one(
    root: Path,
    references: Path,
    run: Path,
    out: Path,
    n: str,
    arm: str,
    rank: int,
    pick: Row,
) -> Row:
    model = run / pick["model"]
    if hashlib.sha256(model.read_bytes()).hexdigest() != pick["sha256"]:
        raise ValueError(f"selected structure changed in {model}")
    spec = fleet.reference(n)
    panel.checked(references, spec)
    reference = references / spec["path"]
    sys.path[:0] = [str(root), str(root / "benchmark")]
    scorer = importlib.import_module("scoring.score")
    pp = importlib.import_module("runner.postprocess")
    for mod, path in (
        (scorer, "benchmark/scoring/score.py"),
        (pp, "runner/postprocess.py"),
    ):
        if not mod.__file__ or Path(mod.__file__).resolve() != (root / path).resolve():
            raise ValueError(f"use the requested Nucleo checkout for {path}")
    # All chain IDs in this panel already fit a PDB and need no shortening.
    gemmi = importlib.import_module("gemmi")
    if any(len(ch.name) > 2 for ch in gemmi.read_structure(str(model))[0]):
        raise ValueError("long chain ID outside the public fleet panel")
    folder = out / pick["member"]
    folder.mkdir()
    start = time.monotonic()
    stats = pp.postprocess(model, out_dir=folder, **RECIPE)
    seconds = time.monotonic() - start
    refined = folder / f"{model.stem}.refined.cif"
    if stats.status not in ("ok", "openmm_failed") or not refined.is_file():
        raise ValueError(f"missing refined structure for {model}: {stats.status}")
    row: Row = {
        "target": n,
        "runner": arm,
        "rank": rank,
        "member": pick["member"],
        "seed": pick["seed"],
        "sample": pick["index"],
        "plddt": pick["plddt"],
        "relax_status": stats.status,
        "relax_s": round(seconds, 4),
    }
    for key, path in (("raw", model), ("relaxed", refined)):
        result = scores(scorer.score_pair(path, reference, target_key=n), n)
        row.update({f"{key}_{k}": v for k, v in result.items()})
    return row


def evaluate(
    root: Path,
    references: Path,
    features: Path,
    run: Path,
    out: Path,
    n: str,
    arm: str,
    workers: int,
) -> list[Row]:
    picks = json.loads((run / "selected.json").read_bytes())
    if fleet.select(features, run, n, arm) != picks:
        raise ValueError(f"predictions or selection changed for {n}")
    return score_picks(root, references, run, out, picks, workers)


def score_picks(
    root: Path, references: Path, run: Path, out: Path, picks: Row, workers: int
) -> list[Row]:
    n, arm = picks["target"], picks["runner"]
    top = picks["top"]
    if len(top) != 5 or {r["member"] for r in top} != set(fleet.MEMBERS):
        raise ValueError(f"expected one prediction per fleet member for {n}")
    if not 1 <= workers <= 5:
        raise ValueError("expected 1 to 5 workers")
    out.mkdir(parents=True, exist_ok=True)
    # The optional raw-pool check may already have written its own file.
    if any(p.name != "pool.csv" for p in out.iterdir()):
        raise FileExistsError(f"choose a fresh score directory for {n}")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = [
            pool.submit(evaluate_one, root, references, run, out, n, arm, i, p)
            for i, p in enumerate(top, 1)
        ]
        rows = [task.result() for task in pending]
    with (out / "scores.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--nucleo", type=Path, default=HERE.parents[3])
    cli.add_argument("--references", type=Path)
    cli.add_argument("--features", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1, choices=range(1, 6))
    cli.add_argument("--runner", choices=("release", "native"), required=True)
    cli.add_argument("targets", nargs="*", metavar="ID")
    args = fleet.parse_options(cli)
    names = args.targets or list(panel.PANEL)
    if len(set(names)) != len(names) or set(names) - fleet.with_reference():
        cli.error("use distinct public panel IDs")
    os.environ.update(
        OPENMM_DEFAULT_PLATFORM="CPU", OPENMM_CPU_THREADS="1", CUDA_VISIBLE_DEVICES="-1"
    )
    for n in names:
        rows = evaluate(
            args.nucleo.resolve(),
            (args.references or args.nucleo).resolve(),
            args.features,
            args.run / n,
            args.out / n,
            n,
            args.runner,
            args.workers,
        )
        print(
            n,
            args.runner,
            max(r["relaxed_tm"] for r in rows),
            max(r["relaxed_lddt_ost"] for r in rows),
            flush=True,
        )


if __name__ == "__main__":
    main()
