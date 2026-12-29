"""Freeze the five relaxed CASP17 candidates before experimental references are available."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fleet
import score_fleet

Row = dict[str, Any]


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def finalize_one(root: Path, run: Path, out: Path, pick: Row) -> Row:
    raw = run / pick["model"]
    if digest(raw) != pick["sha256"]:
        raise ValueError(f"selected file changed in {raw}")
    sys.path.insert(0, str(root))
    pp = importlib.import_module("runner.postprocess")
    if (
        not pp.__file__
        or Path(pp.__file__).resolve() != (root / "runner/postprocess.py").resolve()
    ):
        raise ValueError("unexpected Nucleo postprocessor")
    folder = out / pick["member"]
    folder.mkdir()
    stats = pp.postprocess(raw, out_dir=folder, **score_fleet.RECIPE)
    refined = folder / (raw.stem + ".refined.cif")
    if stats.status not in ("ok", "openmm_failed") or not refined.is_file():
        raise ValueError(f"no valid refined structure for {raw}")
    return {
        "member": pick["member"],
        "status": stats.status,
        "raw_sha256": pick["sha256"],
        "file": str(refined.relative_to(out)),
        "sha256": digest(refined),
    }


def freeze(
    root: Path, features: Path, run: Path, out: Path, n: str, runner: str, workers: int
) -> Row:
    if (
        n not in fleet.CASP17
        or runner not in ("native", "release")
        or not 1 <= workers <= 5
    ):
        raise ValueError(
            "expected an archived target, native or release, and 1 to 5 workers"
        )
    selected = run / "selected.json"
    picks = fleet.select(features, run, n, runner)
    if json.loads(selected.read_bytes()) != picks:
        raise ValueError(f"selection changed for {n}")
    out.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [
            pool.submit(finalize_one, root.resolve(), run, out, row)
            for row in picks["top"]
        ]
        rows = [t.result() for t in tasks]
    result = {
        "target": n,
        "runner": runner,
        "selection_sha256": digest(selected),
        "rows": rows,
    }
    with (out / "frozen.json").open("x") as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--nucleo", type=Path, default=HERE.parents[3])
    cli.add_argument("--features", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--runner", choices=("native", "release"), required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("targets", nargs="*", metavar="ID")
    args = cli.parse_args()
    names = args.targets or list(fleet.CASP17)
    if len(names) != len(set(names)) or set(names) - fleet.CASP17.keys():
        cli.error("use distinct archived RNA targets")
    os.environ.update(
        OPENMM_DEFAULT_PLATFORM="CPU", OPENMM_CPU_THREADS="1", CUDA_VISIBLE_DEVICES="-1"
    )
    for n in names:
        out = freeze(
            args.nucleo,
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
            sum(r["status"] == "ok" for r in out["rows"]),
            "of five relaxed",
            flush=True,
        )


if __name__ == "__main__":
    main()
