"""Prepare and select the public fleet panel with the Python standard library."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import panel

Row = dict[str, Any]
MEMBERS = ("Distilled-3", "Distilled-2", "Distilled-1", "PDB-1", "PDB-2")
RNA_ONLY = {"Distilled-1", "PDB-2"}
SEEDS = (101, 102, 103)
SOURCE = HERE / "fleet_inputs.sha256"


def sources(name: str) -> dict[str, dict[str, str]]:
    if name not in panel.PANEL:
        raise ValueError(f"unknown target {name}")
    items = {}
    for row in SOURCE.read_text().splitlines():
        digest, path = row.split()
        p = Path(path)
        if p.parent.name == name.lower():
            items[p.name] = {"path": path, "sha256": digest}
    msa = "A.MSA.fasta" if "A.MSA.fasta" in items else "A.a3m"
    if (
        set(items) != {"input.json", "A.templates.csv", msa}
        or items[msa]["sha256"] != panel.PANEL[name]["msa"]["sha256"]
    ):
        raise ValueError(f"incomplete fleet manifest for {name}")
    items["msa"] = items.pop(msa)
    return items


def job(features: Path, name: str, member: str) -> Row:
    """Translate the released, already aligned single-RNA inputs for this panel."""
    if member not in MEMBERS:
        raise ValueError(f"unknown member {member}")
    inputs = sources(name)
    (source,) = json.loads(panel.checked(features, inputs["input.json"]))
    rna, *others = source["sequences"]
    seq = rna["rnaSequence"]["sequence"]
    msa = panel.checked(features, inputs["msa"]).decode()
    if (
        source["name"].upper() != name
        or set(source) - {"name", "sequences", "covalent_bonds"}
        or source.get("covalent_bonds")
        or rna != {"rnaSequence": {"sequence": seq, "count": 1}}
        or len(seq) != panel.PANEL[name]["length"]
        or set(seq) - set("ACGU")
        or not msa.startswith(">")
        or msa.splitlines()[1] != seq
    ):
        raise ValueError(f"unexpected RNA for {name}")
    out: Row = {
        "name": source["name"],
        "version": 2,
        "dialect": "alphafold3",
        "sequences": [{"rna": {"id": "A", "sequence": seq, "unpairedMsa": msa}}],
    }
    for i, other in enumerate(others, 1):
        code = other["ligand"]["ligand"].removeprefix("CCD_")
        if code not in ("IRI", "MG", "K") or other != {
            "ligand": {"count": 1, "ligand": "CCD_" + code}
        }:
            raise ValueError(f"unexpected ligand for {name}")
        if member not in RNA_ONLY:
            out["sequences"].append({"ligand": {"id": chr(65 + i), "ccdCodes": [code]}})
    if member != "PDB-1":
        csv_text = panel.checked(features, inputs["A.templates.csv"]).decode()
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        if len(rows) != len(seq) or any(
            row["resname"] != seq[i - 1] or int(row["ID"].rsplit("_", 1)[1]) != i
            for i, row in enumerate(rows, 1)
        ):
            raise ValueError(f"misaligned template rows for {name}")
        # All 60 ungated slots of this frozen panel have a C1' for every residue.
        out["nucleo"] = {
            "templates": [
                {"chain": "A", "text": panel.frame(rows, k, len(seq))}
                for k in range(1, 5)
            ]
        }
    return out


def batch_line(stem: str, seed: int) -> str:
    return f"{stem}/fold.cif --job={stem}/input.json --seed={seed}"


def batch_text(names: list[str], member: str) -> bytes:
    """One model load for all targets, in the release's seed-major order."""
    return "".join(
        batch_line(f"{name}/{member}/{name}_{seed}", seed) + "\n"
        for seed in SEEDS
        for name in names
    ).encode()


def files(features: Path, name: str, member: str) -> dict[str, bytes]:
    doc = job(features, name, member)
    result = {}
    lines = []
    for seed in SEEDS:
        stem = f"{name}_{seed}"
        result[f"{stem}/input.json"] = (
            json.dumps({**doc, "modelSeeds": [seed]}, sort_keys=True) + "\n"
        ).encode()
        lines.append(batch_line(stem, seed))
    result["batch.txt"] = ("\n".join(lines) + "\n").encode()
    return result


def prepare(features: Path, target: Path, name: str, member: str) -> None:
    data = files(features, name, member)
    target.mkdir(parents=True)
    for path, body in data.items():
        (target / path).parent.mkdir(exist_ok=True)
        with (target / path).open("xb") as f:
            f.write(body)


def draws(features: Path, work: Path, name: str, member: str, runner: str) -> list[Row]:
    query = job(features, name, member)
    if runner == "native":
        for key, body in files(features, name, member).items():
            if (work / key).read_bytes() != body:
                raise ValueError(f"native input changed in {work / key}")
    elif runner != "release":
        raise ValueError("unknown runner")
    rows = []
    for seed in SEEDS:
        if runner == "native":
            batch = panel.native_draws(work, work / f"{name}_{seed}", seed)
        else:
            base = work / query["name"] / f"seed_{seed}/predictions"
            batch, _ = panel.release_draws(base, query["name"], seed)
            for row in batch:
                row["model"] = str((base / Path(row["model"]).name).relative_to(work))
        for row in batch:
            rows.append(
                {**row, "member": member, "model": str(Path(member) / row["model"])}
            )
    return rows


def ship(rows: list[Row]) -> list[Row]:
    """Each member contributes one draw. The default native ranking is ignored."""
    expected = {(m, s, k) for m in MEMBERS for s in SEEDS for k in range(5)}
    if (
        len(rows) != len(expected)
        or {(r["member"], r["seed"], r["index"]) for r in rows} != expected
    ):
        raise ValueError("expected 75 distinct member/seed/sample triples")
    if not all(0 < float(r["plddt"]) <= 100 for r in rows):
        raise ValueError("invalid pLDDT")
    ranked = sorted(
        rows,
        key=lambda r: (
            -float(r["plddt"]),
            r["seed"],
            r["index"],
            MEMBERS.index(r["member"]),
        ),
    )
    best: dict[str, Row] = {}
    for row in ranked:
        best.setdefault(row["member"], row)
    return list(best.values())


def select(features: Path, root: Path, name: str, runner: str) -> Row:
    rows = [
        row
        for member in MEMBERS
        for row in draws(features, root / member, name, member, runner)
    ]
    return {
        "target": name,
        "runner": runner,
        "top": ship(rows),
        "draws_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("fetch", "prepare", "select"))
    cli.add_argument("--features", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument(
        "--batch",
        action="store_true",
        help="write or check one native batch file per member",
    )
    cli.add_argument("--runner", choices=("release", "native"), default="native")
    cli.add_argument("targets", nargs="*", metavar="ID")
    args = cli.parse_args()
    targets = args.targets or list(panel.PANEL)
    if len(set(targets)) != len(targets) or set(targets) - panel.PANEL.keys():
        cli.error("use distinct public panel IDs")
    if args.action != "fetch" and args.out is None:
        cli.error("--out is required")
    if args.action == "prepare" and args.runner != "native":
        cli.error("use fleet_predict.py for the release")
    if args.batch:
        if args.action == "fetch" or args.runner != "native":
            cli.error("--batch applies only to native prepare and select")
        for m in MEMBERS:
            path = args.out / f"batch-{m}.txt"
            if args.action == "prepare" and path.exists():
                raise FileExistsError(path)
            if args.action == "select" and path.read_bytes() != batch_text(targets, m):
                raise ValueError(f"unexpected batch for {m}")
    for name in targets:
        if args.action == "fetch":
            for spec in sources(name).values():
                panel.fetch(args.features, spec)
        elif args.action == "prepare":
            for member in MEMBERS:
                prepare(args.features, args.out / name / member, name, member)
        else:
            d = args.out / name
            pick = select(args.features, d, name, args.runner)
            with (d / "selected.json").open("x") as f:
                json.dump(pick, f, sort_keys=True, indent=2, allow_nan=False)
                f.write("\n")

    if args.batch and args.action == "prepare":
        for m in MEMBERS:
            with (args.out / f"batch-{m}.txt").open("xb") as stream:
                stream.write(batch_text(targets, m))


if __name__ == "__main__":
    main()
