"""Relax confidence-ranked public RNA predictions and screen geometry without a reference."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import math
import multiprocessing
import os
import random
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import (
    FIRST_COMPLETED,
    Executor,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import panel

Row = dict[str, Any]
DEFECTS = ("bonds", "angles", "clashes", "inversions")
Attempt = Callable[[Path, Path, bool, int], Row]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def failed_geometry(error: str | None, *, cuda: bool) -> bool:
    """Only a numerical failure of this candidate can trigger a retry."""
    if not error:
        return False
    return (
        "coordinate is NaN" in error
        or "nan_init:" in error
        or (cuda and error.endswith("nonfinite final energy on CUDA"))
    )


def passes(record: Row) -> bool:
    if record["status"] == "openmm_failed":
        return False
    if record["status"] != "ok":
        raise ValueError("unknown OpenMM status")
    drift = float(record["drift"])
    if not math.isfinite(drift) or drift < 0:
        raise ValueError("invalid C1' movement")
    for key in DEFECTS:
        if type(record[key]) is not int or record[key] < 0:
            raise ValueError(f"invalid count for {key}")
    return 0.01 <= drift <= 1.0 and not any(record[k] for k in DEFECTS)


class RetryPlacement:
    """Hold the initial positions for at most one retry of the same input."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.pending: tuple[str, Any] | None = None
        self.reused = False

    def __call__(self, source: Path, guarded: bool, place: Callable[[], Any]) -> Any:
        pending, self.pending = self.pending, None
        self.reused = False
        key = digest(source)
        if guarded and pending is not None:
            if key != pending[0]:
                raise ValueError("hydrogen placement belongs to another input")
            self.reused = True
            return pending[1]
        state = random.getstate()
        try:
            random.seed(self.seed)
            model = place()
        finally:
            random.setstate(state)
        if not guarded:
            self.pending = key, model
        return model


def tools(
    root: Path,
    hydrogen_seed: int | None = None,
    *,
    cuda: bool = False,
    placement_mode: Literal["fresh", "reuse"] | None = None,
) -> Attempt:
    """Use the release's RNA extraction, OpenMM worker, restoration and QC."""
    root = root.resolve()
    paths = [str(root), str(root / "scripts/relax_qc")]
    if sys.path[:2] != paths:
        sys.path[:0] = paths

    def load(name: str, path: str) -> ModuleType:
        module = importlib.import_module(name)
        if not module.__file__ or Path(module.__file__).resolve() != root / path:
            raise ValueError(f"expected {name} from {root}")
        return module

    pp = load("runner.postprocess", "runner/postprocess.py")
    placement = None
    if placement_mode is not None:
        if hydrogen_seed is None:
            raise ValueError("in-process placement needs a hydrogen seed")
        worker = load(
            "runner._postprocess_openmm_worker", "runner/_postprocess_openmm_worker.py"
        )
        if "initial_placement" not in inspect.signature(worker.relax).parameters:
            raise ValueError("use this checkout's worker for --reuse-hydrogens")
        placement = RetryPlacement(hydrogen_seed)
        openmm = importlib.import_module("openmm")
    if cuda and "use_cuda" not in inspect.signature(pp._run_openmm).parameters:
        raise ValueError("use this checkout's worker for --cuda or omit the option")
    if (
        hydrogen_seed is not None
        and "hydrogen_seed" not in inspect.signature(pp._run_openmm).parameters
    ):
        raise ValueError(
            "use this checkout's worker for --hydrogen-seed or omit the option"
        )
    qc = load("bundle_qc", "scripts/relax_qc/bundle_qc.py")
    motion = load("arbitrate_relax", "scripts/relax_qc/arbitrate_relax.py")
    gemmi = importlib.import_module("gemmi")
    if not os.environ.get("NUCLEO_OST"):
        raise ValueError("set NUCLEO_OST to the OpenStructure executable")
    options: Row = {} if hydrogen_seed is None else {"hydrogen_seed": hydrogen_seed}
    if cuda:
        options["use_cuda"] = True

    def attempt(raw: Path, folder: Path, guarded: bool, length: int) -> Row:
        initial, refined = folder / "input.pdb", folder / "openmm.pdb"
        pp._strip_to_rna(raw, initial)
        info = options.copy()
        if placement is None:
            ok, err = pp._run_openmm(
                initial,
                refined,
                model_family="v1",
                max_iter=100,
                k_rest=0.0,
                ribose_chirality_guard=guarded,
                **options,
            )
        else:
            if not guarded or placement_mode == "fresh":
                placement.pending = None
            placement.reused = False
            try:
                worker.relax(
                    initial,
                    refined,
                    k_kjmol_nm2=0.0,
                    max_iter=100,
                    ribose_chirality_guard=guarded,
                    use_cuda=cuda,
                    initial_placement=placement,
                )
                ok, err = True, None
            except (RuntimeError, openmm.OpenMMException) as exc:
                ok, err = False, str(exc)
            if placement_mode == "reuse":
                info.update(reuse_hydrogens=True, reused=placement.reused)
        if not ok:
            # A missing package or broken worker must stop the evaluation.
            if failed_geometry(err, cuda=cuda):
                return {"status": "openmm_failed", "reason": err, **info}
            raise RuntimeError(f"OpenMM failed for {raw} ({err})")
        original, relaxed = folder / "original.pdb", folder / "relaxed.pdb"
        final = folder / "final.pdb"
        gemmi.read_structure(str(raw)).write_pdb(str(original))
        gemmi.read_structure(str(refined)).write_pdb(str(relaxed))
        subprocess.run(
            [
                sys.executable,
                "-IB",
                str(root / "scripts/restore_pdb_atoms_and_bfactors.py"),
                "--original",
                str(original),
                "--refined",
                str(relaxed),
                "--out",
                str(final),
                "--drop-5p",
            ],
            check=True,
            timeout=60,
        )
        before, after = motion.c1_coords(raw), motion.c1_coords(final)
        count, bad = qc.chirality(gemmi.read_structure(str(final)))
        if (
            not before
            or not after
            or before.keys() != after.keys()
            or len(before) != length
            or count != length
        ):
            raise ValueError(f"incomplete RNA coordinates in {folder}")
        stereo = qc.run_ost([final])[str(final.resolve())]
        return {
            "status": "ok",
            **info,
            "drift": motion.drift(before, after),
            "inversions": len(bad),
            **{k: stereo[k] for k in DEFECTS[:-1]},
            "sha256": digest(final),
        }

    return attempt


@dataclass(frozen=True)
class SeededWorker:
    """Pass settings to child processes without sharing OpenMM or random state."""

    root: Path
    seed: int
    cuda: bool
    control: Literal["fresh", "by-target"] | None = None


def _one_target(
    target: str,
    candidates: list[Row],
    *,
    work: Path,
    out: Path,
    attempt: Attempt | SeededWorker | None,
    start: int = 1,
) -> Row:
    if isinstance(attempt, SeededWorker):
        attempt = tools(
            attempt.root,
            attempt.seed,
            cuda=attempt.cuda,
            placement_mode="fresh" if attempt.control == "fresh" else "reuse",
        )
    top: list[Row] = []
    attempts: list[Row] = []
    variants: set[tuple[bool, bool, int | None]] = set()
    for rank, row in enumerate(candidates, start):
        source = work / row["model"]
        standard_ok = False
        for guarded in (False, True):
            variant = "guarded" if guarded else "standard"
            folder = out / target / f"{rank:02d}-{variant}"
            path = folder / "result.json"
            info = {"raw": row["sha256"], "rank": rank, "variant": variant}
            if attempt is not None:
                folder.mkdir(parents=True)
                check = attempt(source, folder, guarded, panel.PANEL[target]["length"])
                if digest(source) != row["sha256"]:
                    raise ValueError("input changed during relaxation")
                with path.open("x") as f:
                    json.dump({**info, **check}, f, allow_nan=False, indent=2)
            record = json.loads(path.read_bytes())
            if any(record[k] != v for k, v in info.items()):
                raise ValueError(f"wrong raw model or method in {path}")
            cuda = record.get("use_cuda", False)
            reuse = record.get("reuse_hydrogens", False)
            seed = record.get("hydrogen_seed")
            if (
                type(cuda) is not bool
                or type(reuse) is not bool
                or (seed is not None and type(seed) is not int)
            ):
                raise ValueError(f"invalid OpenMM platform in {path}")
            if reuse:
                used = record.get("reused")
                if (
                    seed is None
                    or type(used) is not bool
                    or (used and not guarded)
                    or (guarded and standard_ok and not used)
                ):
                    raise ValueError(f"invalid hydrogen retry in {path}")
            elif "reused" in record:
                raise ValueError(f"unexpected hydrogen retry in {path}")
            variants.add((cuda, reuse, seed))
            if not guarded:
                standard_ok = record["status"] == "ok"
            passed = passes(record)
            attempts.append({**info, "receipt": digest(path), "passed": passed})
            if record["status"] == "ok":
                final = folder / "final.pdb"
                if digest(final) != record["sha256"]:
                    raise ValueError(f"relaxed model changed in {folder}")
                if passed:
                    top.append(
                        {
                            **row,
                            "rank": rank,
                            "variant": variant,
                            "model": str(final.relative_to(out)),
                            "sha256": record["sha256"],
                        }
                    )
                    break
        if len(top) == 5:
            break
    if len(variants) != 1:
        raise ValueError(f"mixed OpenMM platforms for {target}")
    choice: Row = {"top": top, "attempts": attempts}
    cuda, reuse, seed = variants.pop()
    if cuda:
        choice["use_cuda"] = True
    if reuse:
        choice.update(reuse_hydrogens=True, hydrogen_seed=seed)
    return choice


def _dispatch(
    work: Path,
    out: Path,
    pools: dict[str, list[Row]],
    attempt: Attempt | SeededWorker,
    executor: Executor,
    workers: int,
) -> None:
    """Launch only ranks that the serial screen must visit, longest RNAs first."""
    order = sorted(pools, key=lambda t: panel.PANEL[t]["length"], reverse=True)
    sent = dict.fromkeys(order, 0)
    needed = dict.fromkeys(order, 5)
    pending: dict[Future[Row], str] = {}
    while True:
        for t in order:
            while len(pending) < workers and sent[t] < min(needed[t], len(pools[t])):
                row = pools[t][sent[t]]
                sent[t] += 1
                job = executor.submit(
                    _one_target,
                    t,
                    [row],
                    work=work,
                    out=out,
                    attempt=attempt,
                    start=sent[t],
                )
                pending[job] = t
        if not pending:
            return
        for job in wait(pending, return_when=FIRST_COMPLETED).done:
            # An unsuccessful rank makes exactly one more rank necessary, even
            # when jobs finish out of order. Each job includes its own retry.
            t = pending.pop(job)
            if not job.result()["top"]:
                needed[t] += 1


def screen(
    work: Path,
    out: Path,
    attempt: Attempt | SeededWorker | None = None,
    *,
    workers: int = 1,
) -> Row:
    """Run or replay the same choices. A missing score cannot affect the order."""
    if workers < 1:
        raise ValueError("workers must be positive")
    raw, pools = panel.ranked(work)
    if json.loads((work / "selected.json").read_bytes()) != raw:
        raise ValueError("the selected predictions or their input files changed")
    if attempt is not None:
        out.mkdir(parents=True)
    result: Row = {"mode": raw["mode"], "quick": raw.get("quick", False), "choices": {}}
    if raw.get("runner") == "release":
        result["runner"] = "release"

    one_target = partial(_one_target, work=work, out=out, attempt=attempt)
    if workers == 1:
        result["choices"] = {t: one_target(t, rows) for t, rows in pools.items()}
    else:
        pool: Executor
        if isinstance(attempt, SeededWorker):
            limit = min(
                workers, len(pools) * (1 if attempt.control == "by-target" else 5)
            )
            pool = ProcessPoolExecutor(
                max_workers=limit, mp_context=multiprocessing.get_context("spawn")
            )
        else:
            pool = ThreadPoolExecutor(max_workers=min(workers, len(pools)))
        with pool:
            if isinstance(attempt, SeededWorker) and attempt.control != "by-target":
                _dispatch(work, out, pools, attempt, pool, limit)
                # Read completed records in confidence order, just as in replay.
                result["choices"] = {
                    t: _one_target(t, rows, work=work, out=out, attempt=None)
                    for t, rows in pools.items()
                }
            else:
                result["choices"] = dict(
                    zip(pools, pool.map(one_target, pools, pools.values()), strict=True)
                )
    modes = {
        (
            v.get("use_cuda", False),
            v.get("reuse_hydrogens", False),
            v.get("hydrogen_seed"),
        )
        for v in result["choices"].values()
    }
    if len(modes) != 1:
        raise ValueError("mixed OpenMM platforms in the panel")
    dest = out / "selected.json"
    if attempt is not None:
        with dest.open("x") as f:
            json.dump(result, f, allow_nan=False, indent=2)
    elif json.loads(dest.read_bytes()) != result:
        raise ValueError("relaxed selection or geometry records changed")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--nucleo", type=Path, default=HERE / "../../../..")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--cuda",
        action="store_true",
        help="use OpenMM CUDA for both hydrogen placement and minimisation",
    )
    method = p.add_mutually_exclusive_group()
    method.add_argument(
        "--control",
        choices=("fresh", "by-target"),
        help="benchmark only, repeat placement in process or reuse it with one worker per active RNA",
    )
    method.add_argument(
        "--reuse-hydrogens",
        action="store_true",
        help="reuse initial positions only for a seeded retry of the same prediction",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="number of concurrent workers (each needs its own OpenMM context)",
    )
    p.add_argument(
        "--hydrogen-seed",
        type=int,
        help="start both variants from the same hydrogen placement using the worker in this checkout",
    )
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
    if (args.reuse_hydrogens or args.control) and args.hydrogen_seed is None:
        p.error("--reuse-hydrogens and --control require --hydrogen-seed")
    if args.out.exists():
        p.error("choose a fresh output directory")
    if args.cuda:
        if os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1"):
            p.error("--cuda needs a visible device")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.update(
        OPENMM_CPU_THREADS="1",
        OPENMM_DEFAULT_PLATFORM="CPU",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    result = screen(
        args.run.resolve(),
        args.out.resolve(),
        SeededWorker(args.nucleo.resolve(), args.hydrogen_seed, args.cuda, args.control)
        if args.reuse_hydrogens or args.control
        else tools(args.nucleo.resolve(), args.hydrogen_seed, cuda=args.cuda),
        workers=args.workers,
    )
    for target, chosen in result["choices"].items():
        print(
            target,
            len(chosen["attempts"]),
            "attempts, kept ranks",
            [r["rank"] for r in chosen["top"]],
        )


if __name__ == "__main__":
    main()
