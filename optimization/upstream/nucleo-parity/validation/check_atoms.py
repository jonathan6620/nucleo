"""Check every atom of each matched FP32 pair, including residue and atom order."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import gemmi
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pairs import read, require, sha, verify  # noqa: E402

Label = tuple[str, int, str, str, str, str, str]
Array = np.ndarray[Any, Any]


def atoms(file: Path) -> tuple[list[Label], Array]:
    structure = gemmi.read_structure(str(file))
    require(len(structure) == 1, f"Expected one model in {file}")
    labels: list[Label] = []
    numbers = []
    for chain in structure[0]:
        for res in chain:
            residue_id = res.seqid.num
            if residue_id is None:
                raise ValueError(f"Missing residue number in {file}")
            for atom in res:
                labels.append(
                    (
                        chain.name,
                        residue_id,
                        res.seqid.icode,
                        res.name,
                        atom.name,
                        atom.altloc,
                        atom.element.name,
                    )
                )
                numbers.append((*atom.pos.tolist(), atom.b_iso, atom.occ))
    require(
        labels and len(labels) == len(set(labels)),
        f"Duplicate or absent atom in {file}",
    )
    values = np.array(numbers, dtype=np.float64)
    require(np.isfinite(values).all(), f"Nonfinite value in {file}")
    return labels, values


def compare(native: Path, release: Path, table: Path) -> dict[str, Any]:
    from scoring import score

    data = read(table)
    require(
        data["original_dtype"] == "fp32"
        and "--f32" in data["settings"]
        and not data["ordered"]
        and not data["cudnn_tf32"],
        "Expected matched FP32",
    )
    targets = [name for name, _ in data["jobs"]]
    n = data["samples"]
    rows = []
    for case in data["rows"]:
        name, seed, draw, rank = (case[k] for k in ("target", "seed", "draw", "rank"))
        stem = "fold" if n == 1 else f"fold_sample{draw}"
        pdb = native / f"{targets.index(name):02}-{name}" / (stem + ".pdb")
        cif = (
            release
            / "output"
            / name
            / f"seed_{seed}"
            / "predictions"
            / f"{name}_seed_{seed}_sample_{rank}.cif"
        )
        verify(pdb, case["digests"]["candidate"])
        verify(cif, case["digests"]["original"])
        a, p = atoms(pdb)
        b, q = atoms(cif)
        require(a == b, f"Atom label or order mismatch for {pdb}")
        require(np.array_equal(p[:, 4], q[:, 4]), f"Occupancy mismatch for {pdb}")
        rows.append(
            dict(
                target=name,
                seed=seed,
                draw=draw,
                atoms=len(a),
                rmsd=round(float(score._kabsch_rmsd(p[:, :3], q[:, :3])), 6),
                max_abs_b_delta=round(float(np.max(np.abs(p[:, 3] - q[:, 3]))), 5),
            )
        )
    for name in targets:
        draws = [row["draw"] for row in rows if row["target"] == name]
        require(sorted(draws) == list(range(n)), f"Incomplete draws for {name}")
    return dict(pairs_sha256=sha(table), rows=rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--run",
        nargs=3,
        action="append",
        required=True,
        metavar=("NATIVE", "RELEASE", "PAIRS"),
        type=Path,
    )
    p.add_argument("--benchmark", type=Path, default=Path("quality/benchmark"))
    args = p.parse_args()
    sys.path[:0] = [str(args.benchmark.resolve()), str(Path("quality/lib").resolve())]
    runs = [compare(*argspec) for argspec in args.run]
    rows = [row for run in runs for row in run["rows"]]
    require(
        len({(r["target"], r["seed"], r["draw"]) for r in rows}) == len(rows),
        "Duplicate pair",
    )
    summary = dict(
        pairs=len(rows),
        atoms=sum(r["atoms"] for r in rows),
        max_rmsd=max(r["rmsd"] for r in rows),
        max_abs_b_delta=max(r["max_abs_b_delta"] for r in rows),
    )
    print(summary)
    with args.output.open("x") as f:
        json.dump(dict(summary=summary, runs=runs), f, indent=2, allow_nan=False)
        f.write("\n")
    require(summary["max_rmsd"] <= 0.05, "All-atom RMSD over 0.05 Å")


if __name__ == "__main__":
    main()
