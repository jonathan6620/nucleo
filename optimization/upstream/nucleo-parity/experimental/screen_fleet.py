"""Screen exactly five confidence choices per RNA on CUDA. Never replace a failure."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fleet
import panel
import relax_panel as rp

Row = dict[str, Any]


def frozen(
    features: Path, run: Path, arm: str, names: list[str]
) -> dict[str, list[Row]]:
    pools = {}
    for name in names:
        root = run / name
        saved = json.loads((root / "selected.json").read_bytes())
        if saved != fleet.select(features, root, name, arm):
            raise ValueError(f"predictions or confidence selection changed for {name}")
        # The panel dispatcher resolves all paths against the same run.
        pools[name] = [
            {**row, "model": str(Path(name) / row["model"])} for row in saved["top"]
        ]
    return pools


def screen(
    run: Path,
    out: Path,
    pools: dict[str, list[Row]],
    workers: int,
    *,
    verify_only: bool,
) -> dict[str, Row]:
    if not verify_only:
        out.mkdir(parents=True)
        worker = rp.SeededWorker(HERE.parents[3], 101, True)
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            rp._dispatch(run, out, pools, worker, pool, workers)

    # Replay each attempt in confidence order, including unsuccessful retries.
    choices = {}
    for name, rows in pools.items():
        result = rp._one_target(name, rows, work=run, out=out, attempt=None)
        if (
            not result.get("use_cuda")
            or not result.get("reuse_hydrogens")
            or result.get("hydrogen_seed") != 101
            or len(result["attempts"]) != len(list((out / name).glob("*/result.json")))
        ):
            raise ValueError(
                f"unexpected screening method or extra attempts for {name}"
            )
        choices[name] = result
    path = out / "selected.json"
    if verify_only:
        if choices != json.loads(path.read_bytes()):
            raise ValueError("screened choices or geometry records changed")
    else:
        with path.open("x") as f:
            json.dump(choices, f, allow_nan=False, indent=2)
    return choices


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--features", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--runner", choices=("native", "release"), required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--verify-only", action="store_true", help="replay records on CPU")
    cli.add_argument("targets", nargs="*", metavar="ID")
    args = cli.parse_args()
    names = args.targets or list(panel.PANEL)
    if len(set(names)) != len(names) or set(names) - panel.PANEL.keys():
        cli.error("use distinct public panel IDs")
    if not 1 <= args.workers <= 5 * len(names):
        cli.error("workers must be between 1 and the number of selected structures")
    if not args.verify_only and args.out.exists():
        cli.error("choose a fresh output directory")
    if not args.verify_only and os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in (
        "",
        "-1",
    ):
        cli.error("CUDA screening requires a visible device")
    os.environ.update(
        OPENMM_CPU_THREADS="1",
        OPENMM_DEFAULT_PLATFORM="CPU",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    run = args.run.resolve()
    pools = frozen(args.features, run, args.runner, names)
    choices = screen(
        run, args.out.resolve(), pools, args.workers, verify_only=args.verify_only
    )
    print("target,attempts,passed_without_retry,passed,first_rank_passed")
    for name, result in choices.items():
        accepted = result["top"]
        print(
            name,
            len(result["attempts"]),
            sum(r["variant"] == "standard" for r in accepted),
            len(accepted),
            int(any(r["rank"] == 1 for r in accepted)),
            sep=",",
        )


if __name__ == "__main__":
    main()
