"""Relax confidence-ranked public RNA predictions and screen geometry without a reference."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import Any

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


def tools(
    root: Path, hydrogen_seed: int | None = None, *, cuda: bool = False
) -> Attempt:
    """Use the release's RNA extraction, OpenMM worker, restoration and QC."""
    root = root.resolve()
    sys.path[:0] = [str(root), str(root / "scripts/relax_qc")]

    def load(name: str, path: str) -> ModuleType:
        module = importlib.import_module(name)
        if not module.__file__ or Path(module.__file__).resolve() != root / path:
            raise ValueError(f"expected {name} from {root}")
        return module

    pp = load("runner.postprocess", "runner/postprocess.py")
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
        ok, err = pp._run_openmm(
            initial,
            refined,
            model_family="v1",
            max_iter=100,
            k_rest=0.0,
            ribose_chirality_guard=guarded,
            **options,
        )
        if not ok:
            # A missing package or broken worker must stop the evaluation.
            if failed_geometry(err, cuda=cuda):
                return {"status": "openmm_failed", "reason": err, **options}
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
            **options,
            "drift": motion.drift(before, after),
            "inversions": len(bad),
            **{k: stereo[k] for k in DEFECTS[:-1]},
            "sha256": digest(final),
        }

    return attempt


def screen(
    work: Path, out: Path, attempt: Attempt | None = None, *, workers: int = 1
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

    def one_target(target: str) -> Row:
        top: list[Row] = []
        attempts: list[Row] = []
        variants: set[bool] = set()
        for rank, row in enumerate(pools[target], 1):
            source = work / row["model"]
            for guarded in (False, True):
                variant = "guarded" if guarded else "standard"
                folder = out / target / f"{rank:02d}-{variant}"
                path = folder / "result.json"
                info = {"raw": row["sha256"], "rank": rank, "variant": variant}
                if attempt is not None:
                    folder.mkdir(parents=True)
                    check = attempt(
                        source, folder, guarded, panel.PANEL[target]["length"]
                    )
                    if digest(source) != row["sha256"]:
                        raise ValueError("input changed during relaxation")
                    with path.open("x") as f:
                        json.dump({**info, **check}, f, allow_nan=False, indent=2)
                record = json.loads(path.read_bytes())
                if any(record[k] != v for k, v in info.items()):
                    raise ValueError(f"wrong raw model or method in {path}")
                cuda = record.get("use_cuda", False)
                if type(cuda) is not bool:
                    raise ValueError(f"invalid OpenMM platform in {path}")
                variants.add(cuda)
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
        if variants.pop():
            choice["use_cuda"] = True
        return choice

    # Only independent RNAs can run in parallel. Keep the early stop within each RNA.
    if workers == 1:
        result["choices"] = {target: one_target(target) for target in pools}
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(pools))) as pool:
            result["choices"] = dict(
                zip(pools, pool.map(one_target, pools), strict=True)
            )
    if len({v.get("use_cuda", False) for v in result["choices"].values()}) != 1:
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
    p.add_argument(
        "--workers", type=int, default=1, help="process this many targets concurrently"
    )
    p.add_argument(
        "--hydrogen-seed",
        type=int,
        help="start both variants from the same hydrogen placement using the worker in this checkout",
    )
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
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
        tools(args.nucleo.resolve(), args.hydrogen_seed, cuda=args.cuda),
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
